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
#[cfg(unix)]
pub mod fork;
pub mod isolate;
pub mod lane;
pub mod library;
pub mod memory;
pub mod osr;
mod omp;
pub(crate) mod parallel;
pub mod panic;
pub mod resources;
pub mod track;

use std::cell::Cell;
use std::sync::{Arc, RwLock};

use dark_lang_adt::map::{AppendVec, ConcurrentEntry, ConcurrentMap};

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
        passes::{VM_CHECKS, VM_CHECKS_OPTIMIZED, VM_LOWER, VM_LOWER_COMPTIME, register_standard},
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
    Simd(Arc<simd::Simd>),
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
    name: &'a str,
    op_id: crate::parser::ir::dialect::op_id::DialectOpId,
    /// The function that runs, for a region of it that runs on its own (`parallel`).
    unit: &'a Arc<Unit>,
    func: OpId,
    code: &'a Arc<code::FuncCode>,
    function: &'a str,
}

impl<'a> VmFrame<'a> {
    /// The name of the op that runs (cached: no lookup).
    #[inline]
    pub fn op_name(&self) -> &'a str {
        self.name
    }

    /// Packed `(dialect_id, op_id)` of the op that runs (cached: single u32 comparison).
    #[inline]
    pub fn op_id(&self) -> crate::parser::ir::dialect::op_id::DialectOpId {
        self.op_id
    }

    fn reg(&self, value: ValueId) -> Result<&Value, String> {
        self.code
            .slot(value)
            .and_then(|i| self.regs.get(i))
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
        let at = self
            .code
            .slot(result)
            .ok_or("a result outside its function")?;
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

/// Raw `extern "C"` scalar host function that the VM's JIT and bytecode loops can call
/// directly with zero [`Value`] boxing.
///
/// The final `*mut u8` parameter is the `bail` flag: if the host function needs to report an
/// error or trigger a scheduler wait, it writes `1` to `*bail` and returns `0`. The VM then
/// falls back to the paired [`HostFn`] to produce the exact `Err(String)` message or wait
/// sentinel. Functions registered as fast hosts should be pure/idempotent or replay-safe if a
/// later call in the same JIT frame bails out.
#[derive(Clone, Copy)]
pub enum FastHostFn {
    Arity0(extern "C" fn(*mut u8) -> i64),
    Arity1(extern "C" fn(i64, *mut u8) -> i64),
    Arity2(extern "C" fn(i64, i64, *mut u8) -> i64),
    Arity3(extern "C" fn(i64, i64, i64, *mut u8) -> i64),
    Arity4(extern "C" fn(i64, i64, i64, i64, *mut u8) -> i64),
    Arity5(extern "C" fn(i64, i64, i64, i64, i64, *mut u8) -> i64),
}

impl FastHostFn {
    /// Number of scalar `i64` arguments expected (excluding the trailing `bail: *mut u8`).
    #[inline]
    pub const fn arity(self) -> usize {
        match self {
            Self::Arity0(_) => 0,
            Self::Arity1(_) => 1,
            Self::Arity2(_) => 2,
            Self::Arity3(_) => 3,
            Self::Arity4(_) => 4,
            Self::Arity5(_) => 5,
        }
    }

    /// Raw C function pointer address for JIT emission via `MacroAsm::call_c`.
    #[inline]
    pub fn addr(self) -> usize {
        match self {
            Self::Arity0(f) => f as *const () as usize,
            Self::Arity1(f) => f as *const () as usize,
            Self::Arity2(f) => f as *const () as usize,
            Self::Arity3(f) => f as *const () as usize,
            Self::Arity4(f) => f as *const () as usize,
            Self::Arity5(f) => f as *const () as usize,
        }
    }

    /// Invokes this fast host function directly with raw `i64` arguments.
    #[inline]
    pub fn call_raw(self, args: &[i64], bail: &mut u8) -> Option<i64> {
        let b = bail as *mut u8;
        match (self, args) {
            (Self::Arity0(f), []) => Some(f(b)),
            (Self::Arity1(f), [a0]) => Some(f(*a0, b)),
            (Self::Arity2(f), [a0, a1]) => Some(f(*a0, *a1, b)),
            (Self::Arity3(f), [a0, a1, a2]) => Some(f(*a0, *a1, *a2, b)),
            (Self::Arity4(f), [a0, a1, a2, a3]) => Some(f(*a0, *a1, *a2, *a3, b)),
            (Self::Arity5(f), [a0, a1, a2, a3, a4]) => Some(f(*a0, *a1, *a2, *a3, *a4, b)),
            _ => None,
        }
    }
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
    /// A host function with a direct `extern "C"` scalar fast path (for JIT & bytecode calls) plus a [`HostFn`] fallback.
    FastHost {
        fast: FastHostFn,
        fallback: HostFn,
    },
    /// A function of a dynamic library, declared in IR with `lib = "..."`: the address `dlsym` found, called with the convention its declaration names.
    Extern {
        address: usize,
        sig: Signature,
        /// One of the VM's own heap functions: the interpreter runs it directly, not through libffi (native code still calls its C entry).
        direct: Option<RuntimeFn>,
        /// Optional `@resource(...)` lifecycle metadata for VM resource tracking and reclamation.
        resource: Option<resources::ResourceSpec>,
    },
}

/// The calling convention of an external function (`cc = "..."` next to `lib`).
///
/// * `c`: the platform's C convention (what `dlsym` symbols normally are).
/// * `dark`: the VM's own convention, which does not exist yet; until it does a function with no `cc` is called as `c`.
/// * a named convention of the platform's libffi: `sysv`/`unix64`/`win64`/`gnuw64` on x86-64, `sysv` (also `aapcs64`) on aarch64,
///   `cdecl`/`stdcall`/`fastcall`/`thiscall`/`pascal`/`register` on 32-bit x86, `sysv`/`vfp` on arm, `sysv` on s390x and riscv. One the target does not have is an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cc {
    C,
    Dark,
    Named(&'static str, libffi::middle::FfiAbi),
}

/// The conventions libffi has on this target, by name.
fn named_conventions() -> &'static [(&'static str, libffi::middle::FfiAbi)] {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "s390x",
        target_arch = "riscv64",
        target_arch = "riscv32"
    ))]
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
    #[cfg(any(target_arch = "s390x", target_arch = "riscv64", target_arch = "riscv32"))]
    {
        &[("sysv", r::ffi_abi_FFI_SYSV)]
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "s390x",
        target_arch = "riscv64",
        target_arch = "riscv32"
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
            // a thread native code made has no VM call to give it to: a panic ends the program, as it does in native code there
            if CALL_DEPTH.with(std::cell::Cell::get) == 0 && !vm.is_compile_time() {
                eprintln!("{e}");
                // SAFETY: ends the process
                unsafe { libc::_exit(1) }
            }
            // C cannot take an error back: it is reported where the program can see it, and the result is zero
            raise(format!("{}: {e}", data.name));
            *result = 0;
        }
    }
}

pub use isolate::Termination;

/// Structured outcome of [`Vm::call_isolated`], distinguishing normal returns from intercepted `exit`/`abort`.
#[derive(Clone, Debug, PartialEq)]
pub enum CallOutcome {
    /// Returned normally with a value.
    Return(Value),
    /// Guest called `exit`, `_exit`, `_Exit`, `quick_exit`, or `ExitProcess` with this status code.
    Exit(i32),
    /// Guest called `abort()`.
    Abort,
    /// Stopped by a runtime error, panic, assertion failure, or memory check.
    Error(String),
}

#[derive(Clone, Copy)]
pub(crate) enum RuntimeFn {
    Memcpy,
    Malloc,
    Free,
    Realloc,
    Calloc,
    AlignedAlloc,
    PosixMemalign,
    /// `exit`, `_exit`, `_Exit`, `quick_exit`, `ExitProcess`: isolated to the VM call so the host compiler never exits.
    Exit,
    /// `abort`: isolated to the VM call so the host compiler never aborts.
    Abort,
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

fn runtime_address(which: RuntimeFn) -> usize {
    match which {
        RuntimeFn::Check => heap::native_check as *const () as usize,
        RuntimeFn::Index => heap::native_index as *const () as usize,
        RuntimeFn::Escape => heap::native_escape as *const () as usize,
        RuntimeFn::Bounds => heap::native_bounds as *const () as usize,
        RuntimeFn::Panic => panic::native_panic as *const () as usize,
        RuntimeFn::Malloc => heap::native_malloc as *const () as usize,
        RuntimeFn::Calloc => heap::native_calloc as *const () as usize,
        RuntimeFn::AlignedAlloc => heap::native_aligned_alloc as *const () as usize,
        RuntimeFn::Realloc => heap::native_realloc as *const () as usize,
        RuntimeFn::Free => heap::native_free as *const () as usize,
        RuntimeFn::PosixMemalign => heap::native_posix_memalign as *const () as usize,
        RuntimeFn::Memcpy => heap::native_memcpy as *const () as usize,
        RuntimeFn::Exit => isolate::native_exit as *const () as usize,
        RuntimeFn::Abort => isolate::native_abort as *const () as usize,
    }
}

fn runtime_intercept(symbol: &str) -> Option<RuntimeFn> {
    match symbol {
        "malloc" => Some(RuntimeFn::Malloc),
        "free" => Some(RuntimeFn::Free),
        "realloc" => Some(RuntimeFn::Realloc),
        "calloc" => Some(RuntimeFn::Calloc),
        "aligned_alloc" => Some(RuntimeFn::AlignedAlloc),
        "posix_memalign" => Some(RuntimeFn::PosixMemalign),
        "exit" | "_exit" | "_Exit" | "quick_exit" | "ExitProcess" => Some(RuntimeFn::Exit),
        "abort" => Some(RuntimeFn::Abort),
        _ => None,
    }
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
    /// Live `@resource(...)` OS/C handles acquired through `@import` functions.
    resources: resources::ResourceTable,
    /// Print the memory report when the last handle of the VM goes (see [`Vm::set_leak_report`]).
    leak_report: std::sync::atomic::AtomicBool,
    /// This is a compiler's own VM (see [`Vm::set_compile_time`]).
    compile_time: std::sync::atomic::AtomicBool,
    /// External functions are refused (see [`Vm::refuse_foreign_calls`]).
    foreign_refused: std::sync::atomic::AtomicBool,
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
    asm_thunks: ConcurrentMap<(usize, OpId), Arc<asm::Thunk>>,
    /// The signatures a program declares for host functions it calls (what native code needs to call them).
    host_sigs: ConcurrentMap<String, Signature>,
    debugging: std::sync::atomic::AtomicBool,
    debugger: RwLock<Option<Arc<dyn debug::Debugger>>>,
    runtime: Arc<Runtime>,
    functions: ConcurrentMap<String, Arc<Callable>>,
    hook: RwLock<Option<CallHook>>,
    arg_hook: RwLock<Option<ArgHook>>,
    profiling: std::sync::atomic::AtomicBool,
    libraries: Libraries,
    stubs: AppendVec<Stub>,
    /// The C function pointers made for IR functions (`func.constant`), by name.
    c_pointers: ConcurrentMap<String, usize>,
    /// The bytecode made for functions (see [`Vm::bc_for`]).
    compiled: std::sync::Mutex<Vec<Arc<bc::Bc>>>,
    /// VM-internal unique handles for IR functions whose signatures include non-C aggregates (structs/tuples/arrays).
    ir_fn_pointers: ConcurrentMap<String, usize>,
    /// Reverse lookup from function pointer address (C trampoline or VM-internal handle) to VM function name.
    fn_by_pointer: ConcurrentMap<usize, String>,
    /// Backing 1-byte sentinel slots for `ir_fn_pointers` (`AppendVec` gives stable element addresses for the VM's lifetime).
    ir_fn_tags: AppendVec<u8>,
    /// The code of the regions of parallel loops (see `parallel`), by the module they are in, the op that holds them and the index of the region.
    regions: ConcurrentMap<(usize, OpId, usize), Arc<code::FuncCode>>,
    loader: RwLock<Option<Arc<dyn ObjectLoader>>>,
    max_depth: std::sync::atomic::AtomicUsize,
}

/// Snapshot of VM heap and `@resource` counters taken before a call (pass to [`Vm::reclaim`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmCheckpoint {
    pub allocs: u64,
    pub resources: u64,
}

/// Counts of heap blocks and `@resource` handles freed by [`Vm::reclaim`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reclaimed {
    pub heap_blocks: usize,
    pub resources: usize,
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
        let res_report = self.resources.render_report();
        if !res_report.is_empty() {
            eprint!("{res_report}");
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

thread_local! {
    /// How many [`Vm::call`]s this thread is inside: none on a thread that native code made, where an error has no call to return to.
    static CALL_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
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

/// Whether `lib` names the platform's C library.
fn is_c_library(lib: &str) -> bool {
    matches!(lib, "c" | "m" | "System" | "msvcrt" | "ucrt")
}

/// Whether the external `symbol` of `lib` only reads and writes the memory it is given: the C library's, by name.
fn only_memory(lib: &str, symbol: &str) -> bool {
    is_c_library(lib)
        && matches!(
            symbol,
            "memcpy" | "memmove" | "memset" | "memcmp" | "memchr" | "strlen" | "strcmp" | "strncmp"
        )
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
                functions: ConcurrentMap::default(),
                hook: RwLock::new(None),
                arg_hook: RwLock::new(None),
                profiling: std::sync::atomic::AtomicBool::new(false),
                libraries: Libraries::default(),
                stubs: Default::default(),
                c_pointers: ConcurrentMap::default(),
                compiled: Default::default(),
                ir_fn_pointers: ConcurrentMap::default(),
                fn_by_pointer: ConcurrentMap::default(),
                ir_fn_tags: Default::default(),
                regions: ConcurrentMap::default(),
                loader: RwLock::new(None),
                max_depth: std::sync::atomic::AtomicUsize::new(MAX_DEPTH),
                debugger: RwLock::new(None),
                host_sigs: ConcurrentMap::default(),
                osr: RwLock::new(None),
                deopt: RwLock::new(None),
                deopting: std::sync::atomic::AtomicBool::new(false),
                bytecode: std::sync::atomic::AtomicBool::new(std::env::var_os("DARK_VM_BYTECODE").is_none_or(|v| v != "0")),
                asm: RwLock::new(None),
                gpus: RwLock::new(Vec::new()),
                asm_thunks: ConcurrentMap::default(),
                heap: heap::Heap::new(),
                resources: resources::ResourceTable::default(),
                leak_report: std::sync::atomic::AtomicBool::new(true),
                compile_time: std::sync::atomic::AtomicBool::new(false),
                foreign_refused: std::sync::atomic::AtomicBool::new(false),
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

    /// Monotonic count of heap allocations made in this VM so far (pass to [`Vm::reclaim_since`] after a stopped call).
    pub fn allocation_count(&self) -> u64 {
        self.inner.heap.allocation_count()
    }

    /// Snapshots both heap allocations and `@resource` acquisitions so [`Vm::reclaim`] can clean up everything
    /// created during a panicked or aborted call.
    pub fn checkpoint(&self) -> VmCheckpoint {
        VmCheckpoint {
            allocs: self.inner.heap.allocation_count(),
            resources: self.inner.resources.count(),
        }
    }

    /// Frees every live tracked heap allocation made after `since`, returning how many blocks were reclaimed.
    /// Useful for test runners (`dark test`, doctests) to clean up after a panicked or aborted call without stack unwinding.
    pub fn reclaim_since(&self, since: u64) -> usize {
        self.inner.heap.reclaim_since(since)
    }

    /// Reclaims all `@resource(...)` handles (in LIFO order) and heap allocations created after `since`.
    pub fn reclaim(&self, since: VmCheckpoint) -> Reclaimed {
        let taken = self.inner.resources.take_since(since.resources);
        let mut resources_reclaimed = 0usize;
        for res in taken {
            if self.release_tracked_resource(&res) {
                resources_reclaimed += 1;
            }
        }
        let heap_blocks = self.inner.heap.reclaim_since(since.allocs);
        Reclaimed {
            heap_blocks,
            resources: resources_reclaimed,
        }
    }

    /// Snapshot of all currently unclosed `@resource(...)` handles in this VM.
    pub fn live_resources(&self) -> Vec<resources::LiveResourceInfo> {
        self.inner.resources.snapshot()
    }

    /// Human-readable report of any unclosed `@resource(...)` handles (empty if clean).
    pub fn resource_report(&self) -> String {
        self.inner.resources.render_report()
    }

    fn release_tracked_resource(&self, res: &resources::LiveResource) -> bool {
        let addr_and_sig = if let Some(callable) = self.inner.functions.get(&res.release)
            && let Callable::Extern { address, sig, .. } = &**callable
        {
            Some((*address, sig.clone()))
        } else if let Ok(lib) = self.inner.libraries.get(&res.lib)
            && let Ok(address) = lib.symbol(&res.release)
        {
            Some((
                address,
                Signature {
                    params: res.arg_kinds.clone(),
                    ret: ffi::Kind::Void,
                    variadic: false,
                    abi: res.abi,
                },
            ))
        } else {
            None
        };
        let Some((address, sig)) = addr_and_sig else {
            return false;
        };
        let _current = heap::enter_native(&self.inner.heap);
        // SAFETY: `address` and `sig` come from the declared `@resource(release = ...)` C function.
        unsafe { ffi::call(address, &sig, &res.args) }.is_ok()
    }

    fn call_extern(
        &self,
        name: &str,
        address: usize,
        sig: &Signature,
        resource: Option<&resources::ResourceSpec>,
        args: &[Value],
    ) -> Result<Value, String> {
        let _current = heap::enter_native(&self.inner.heap);
        // SAFETY: the declaration's author wrote this signature for this symbol
        let ret = unsafe { ffi::call(address, sig, args) }.map_err(|e| format!("{name}: {e}"))?;
        if let Some(spec) = resource {
            match spec {
                resources::ResourceSpec::Acquire { .. } => {
                    self.inner.resources.record_acquire(spec, sig, args, &ret);
                }
                resources::ResourceSpec::Release { arg_index } => {
                    if let Some(Value::Int(handle)) = args.get(*arg_index) {
                        self.inner.resources.record_release(*handle);
                    }
                }
            }
        }
        Ok(ret)
    }

    /// Whether the report of what was not freed is printed to stderr when the VM is dropped (it is by default, when there is something to say).
    pub fn set_leak_report(&self, on: bool) {
        self.inner
            .leak_report
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Makes this a compiler's own VM, for running code while compiling: no JIT is ever attached and nobody reads what it
    /// leaves allocated. Calls are then neither counted nor looked up in the runtime (both write to memory every thread
    /// shares, most of what a short function costs when many threads run it), no leak report is printed, and a failed call
    /// does not visit the heap to label what it left (such a VM fails a call each time it has to wait).
    pub fn set_compile_time(&self) {
        self.set_leak_report(false);
        self.inner
            .compile_time
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// From now on a module's external functions are not bound: no library is opened (loading one runs its code), and a
    /// call of one is an error. Only the C library's functions that work on the memory they are given are still real.
    /// For code that is looked at and not trusted to run, as a file that is only checked. Not a sandbox: the VM's memory
    /// accesses are what they were.
    pub fn refuse_foreign_calls(&self, refuse: bool) {
        self.inner
            .foreign_refused
            .store(refuse, std::sync::atomic::Ordering::Relaxed);
    }

    fn is_compile_time(&self) -> bool {
        self.inner.compile_time.load(std::sync::atomic::Ordering::Relaxed)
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
            let address = runtime_address(which);
            let id = self.inner.runtime.declare_function(name)?;
            let stub = self.make_stub(name, &sig)?;
            self.inner.functions.insert(
                name.to_owned(),
                Arc::new(Callable::Extern {
                    address,
                    sig,
                    direct: Some(which),
                    resource: None,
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

    /// Verifies that `[address, address + len)` lies completely within a live VM heap allocation
    /// or a registered runtime data global before dereferencing compile-time VM memory.
    pub fn validate_read(&self, address: usize, len: usize) -> Result<(), String> {
        if address == 0 {
            return Err("cannot dereference null compile-time pointer".into());
        }
        if len == 0 {
            return Ok(());
        }
        if self.inner.heap.contains_live(address, len)? {
            return Ok(());
        }
        if self.inner.runtime.contains_data(address, len) {
            return Ok(());
        }
        Err(format!(
            "pointer {address:#x} ({len} byte(s)) does not point into live compile-time VM memory (stack pointers and arbitrary addresses cannot escape compile time)"
        ))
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
                    Callable::Host(_) | Callable::FastHost { .. } => {
                        self.inner.host_sigs.get(entry.key()).map(|s| s.clone())
                    }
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
            .map(|v| ffi::Kind::of_scalar(ctx, unit.module.value(*v).ty))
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
            [one] => ffi::Kind::of_scalar(ctx, *one)?,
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
            Callable::Host(_) | Callable::FastHost { .. } | Callable::Extern { .. } => None,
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
            ConcurrentEntry::Occupied(_) => Err(format!("`{name}` is already defined")),
            ConcurrentEntry::Vacant(slot) => {
                slot.insert(Arc::new(Callable::Host(Arc::new(f))));
                Ok(())
            }
        }
    }

    /// Adds a host function with both a direct `extern "C"` scalar fast path ([`FastHostFn`]) for
    /// zero-boxing JIT/bytecode calls and a [`HostFn`] fallback used when `fast` sets `*bail = 1`
    /// or when called via the boxed interpreter path.
    pub fn add_fast_host_function(
        &self,
        name: &str,
        fast: FastHostFn,
        fallback: impl Fn(&[Value]) -> Result<Value, String> + Send + Sync + 'static,
    ) -> Result<(), String> {
        match self.inner.functions.entry(name.to_owned()) {
            ConcurrentEntry::Occupied(_) => Err(format!("`{name}` is already defined")),
            ConcurrentEntry::Vacant(slot) => {
                slot.insert(Arc::new(Callable::FastHost {
                    fast,
                    fallback: Arc::new(fallback),
                }));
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

    /// [`Vm::add_built_named`] for a module the caller checked and then optimized: its ownership is not checked again (see
    /// [`VM_CHECKS_OPTIMIZED`]).
    pub fn add_optimized_named(&self, built: &crate::builder::Built, name: &str) -> Result<Vec<String>, String> {
        self.add_module_checked_by(built.ctx.clone(), built.module.clone(), name, VM_CHECKS_OPTIMIZED)
    }

    /// Fast path for loading frontend-lowered comptime functions into the session VM: skips `O(M^2)` symbol
    /// export, redundant frontend-verified `VM_CHECKS`, and libffi C trampoline stub allocation (closures and
    /// vtables still resolve lazily via [`Self::fn_pointer`]).
    /// Lowers a freshly built `Built` module in-place for VM execution (`check-indices` + `VM_LOWER`),
    /// without cloning `built.module`. Pair with [`add_prelowered_comptime_built`] (or serialize
    /// `built.text()` to disk so subsequent runs skip `VM_LOWER` completely).
    pub fn prepare_comptime_built(
        &self,
        built: &mut crate::builder::Built,
    ) -> Result<(), String> {
        built.module.target = host_target().clone();
        // Export built-in VM runtime symbols (malloc, realloc, free, memcpy, etc.) in O(1) so
        // `memref-to-llvm` and heap-allocating stdlib containers (`Vec`, `Dict`, `String`) lower cleanly
        // without the O(M^2) cost of exporting every previously loaded IR function.
        let runtime_exports: Vec<(&str, Option<ffi::Signature>)> = runtime_table()
            .into_iter()
            .map(|(n, _, params, ret)| {
                (
                    n,
                    Some(Signature {
                        params,
                        ret,
                        variadic: false,
                        abi: None,
                    }),
                )
            })
            .collect();
        built
            .module
            .export_symbols(runtime_exports.iter().map(|(n, s)| (*n, s.clone())));
        if self.inner.heap.checking() {
            run_passes(&built.ctx, &mut built.module, "check-indices")?;
        }
        run_passes(&built.ctx, &mut built.module, VM_LOWER_COMPTIME)?;
        Ok(())
    }

    /// Loads an already-lowered `Built` module into the VM by value (zero `Module::clone`, zero
    /// `VM_LOWER` passes).
    pub fn add_prelowered_comptime_built(
        &self,
        mut built: crate::builder::Built,
        name: &str,
    ) -> Result<Vec<String>, String> {
        built.module.target = host_target().clone();
        let unit = Arc::new(Unit {
            ctx: built.ctx,
            module: built.module,
            name: name.to_owned(),
        });
        self.register_comptime_unit(unit)
    }

    pub fn add_comptime_built(
        &self,
        built: &crate::builder::Built,
        name: &str,
    ) -> Result<Vec<String>, String> {
        let mut owned = crate::builder::Built {
            ctx: built.ctx.clone(),
            module: built.module.clone(),
        };
        self.prepare_comptime_built(&mut owned)?;
        self.add_prelowered_comptime_built(owned, name)
    }

    fn register_comptime_unit(&self, unit: Arc<Unit>) -> Result<Vec<String>, String> {
        let externs = self.externs(&unit.ctx, &unit.module)?;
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
            let defined = data.op_id == crate::parser::ir::dialect::op_id::FuncOp::FUNC
                && data
                    .regions
                    .iter()
                    .any(|&r| !unit.module.region(r).blocks.is_empty());
            if defined {
                found.push((unit.module.get_ident(data.sym_name).to_owned(), op));
            }
        }
        let mut names: Vec<String> = Vec::new();
        let undo = |names: &[String]| {
            for added in names {
                self.inner.functions.remove(added);
            }
        };
        for (name, address, sig, direct, resource) in externs {
            if self.inner.functions.contains_key(&name) {
                continue;
            }
            let id = self.inner.runtime.declare_function(&name)?;
            let stub = self.make_stub(&name, &sig)?;
            match self.inner.functions.entry(name.clone()) {
                ConcurrentEntry::Occupied(_) => continue,
                ConcurrentEntry::Vacant(slot) => {
                    slot.insert(Arc::new(Callable::Extern {
                        address,
                        sig,
                        direct,
                        resource,
                    }));
                }
            }
            self.inner.runtime.set_entry(id, stub, Tier::Native);
            names.push(name);
        }
        for (name, op) in found {
            let id = self.inner.runtime.declare_function(&name)?;
            match self.inner.functions.entry(name.clone()) {
                ConcurrentEntry::Occupied(_) => {
                    undo(&names);
                    return Err(format!("`{name}` is already defined"));
                }
                ConcurrentEntry::Vacant(slot) => {
                    slot.insert(Arc::new(Callable::Ir {
                        unit: unit.clone(),
                        op,
                        id,
                        sig: None,
                        stub: 0,
                        code: Default::default(),
                        owns_result: None,
                    }));
                }
            }
            if self.inner.runtime.entry(id) == 0 {
                self.inner.runtime.set_entry(id, IN_VM, Tier::Vm);
            }
            names.push(name);
        }
        let mut relocated = Ok(());
        for op in unit.module.block_ops(unit.module.module_block()) {
            let Some(dialect) = unit
                .module
                .resolve_dialect(&unit.ctx, unit.module.op(op).dialect)
            else {
                continue;
            };
            relocated = dialect.vm_relocate(
                &unit.ctx,
                &unit.module,
                op,
                &self.inner.runtime,
                &mut |name| self.symbol_address(name),
            );
            if relocated.is_err() {
                break;
            }
        }
        let relocated = relocated.and_then(|()| self.write_pending_relocations());
        if let Err(error) = relocated {
            undo(&names);
            return Err(error);
        }
        Ok(names)
    }

    /// Fast path for a proven-pure, self-contained 1-function `#ir` fold module (no calls, globals,
    /// externs, memory, or generic ops): skips `O(M^2)` symbol export, memory/ownership passes, and
    /// libffi stub allocation.
    pub fn add_pure_ir(
        &self,
        ctx: Arc<Context>,
        mut module: Module,
        name: &str,
    ) -> Result<Vec<String>, String> {
        module.target = host_target().clone();
        run_passes(
            &ctx,
            &mut module,
            "verify-structure, verify-types, lower-gen, lower-control-vm, lower-packed, simplify-cfg, lower-vm, verify-lowered",
        )?;
        let unit = Arc::new(Unit {
            ctx,
            module,
            name: name.to_owned(),
        });
        let mut names = Vec::new();
        for op in unit.module.block_ops(unit.module.module_block()) {
            let data = unit.module.op(op);
            let defined = data.op_id == crate::parser::ir::dialect::op_id::FuncOp::FUNC
                && data
                    .regions
                    .iter()
                    .any(|&r| !unit.module.region(r).blocks.is_empty());
            if !defined {
                continue;
            }
            let fn_name = unit.module.get_ident(data.sym_name).to_owned();
            let id = self.inner.runtime.declare_function(&fn_name)?;
            match self.inner.functions.entry(fn_name.clone()) {
                ConcurrentEntry::Occupied(_) => {
                    return Err(format!("`{fn_name}` is already defined"));
                }
                ConcurrentEntry::Vacant(slot) => {
                    slot.insert(Arc::new(Callable::Ir {
                        unit: unit.clone(),
                        op,
                        id,
                        sig: None,
                        stub: 0,
                        code: Default::default(),
                        owns_result: None,
                    }));
                }
            }
            if self.inner.runtime.entry(id) == 0 {
                self.inner.runtime.set_entry(id, IN_VM, Tier::Vm);
            }
            names.push(fn_name);
        }
        Ok(names)
    }

    /// Adds a module a front end made (its ops carry `Loc::Source` of the front end's tokens: the stack traces of errors point at that source, not at IR
    /// text). The standard checks are run on it here.
    pub fn add_module(
        &self,
        ctx: Arc<Context>,
        module: Module,
        name: &str,
    ) -> Result<Vec<String>, String> {
        self.add_module_checked_by(ctx, module, name, VM_CHECKS)
    }

    fn add_module_checked_by(
        &self,
        ctx: Arc<Context>,
        mut module: Module,
        name: &str,
        checks: &str,
    ) -> Result<Vec<String>, String> {
        module.target = host_target().clone();
        module.export_symbols(self.exported_symbols().iter().map(|(n, s)| (n.as_str(), s.clone())));
        standard_checks(&ctx, &mut module, checks)?;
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
            let defined = data.op_id == crate::parser::ir::dialect::op_id::FuncOp::FUNC
                && data
                    .regions
                    .iter()
                    .any(|&r| !unit.module.region(r).blocks.is_empty());
            if defined {
                let naked = is_naked_func(&unit, op);
                let sig = (!naked)
                    .then(|| {
                        unit_attr(&unit, op, "function_type").and_then(|a| match a {
                            AttrValue::Type(ty, _) => {
                                Signature::of(&unit.ctx, *ty, false).and_then(Signature::scalars).ok()
                            }
                            _ => None,
                        })
                    })
                    .flatten();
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
        for (name, address, sig, direct, resource) in externs {
            let id = self.inner.runtime.declare_function(&name)?;
            let stub = self.make_stub(&name, &sig)?;
            match self.inner.functions.entry(name.clone()) {
                ConcurrentEntry::Occupied(_) => {
                    undo(&names);
                    return Err(format!("`{name}` is already defined"));
                }
                ConcurrentEntry::Vacant(slot) => {
                    slot.insert(Arc::new(Callable::Extern {
                        address,
                        sig,
                        direct,
                        resource,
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
                ConcurrentEntry::Occupied(_) => {
                    undo(&names);
                    return Err(format!("`{name}` is already defined"));
                }
                ConcurrentEntry::Vacant(slot) => {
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
                Some(Callable::Host(_) | Callable::FastHost { .. })
            ) {
                continue;
            }
            let Some(AttrValue::Type(ty, _)) = unit_attr(&unit, op, "function_type") else {
                continue;
            };
            let Ok(sig) = Signature::of(&unit.ctx, *ty, false).and_then(Signature::scalars) else {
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

    /// The external functions a module declares: `(name, address, signature, direct)`.
    fn externs(
        &self,
        ctx: &Arc<Context>,
        module: &Module,
    ) -> Result<Vec<(String, usize, Signature, Option<RuntimeFn>, Option<resources::ResourceSpec>)>, String> {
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
            let name = module.get_ident(data.sym_name).to_owned();
            let symbol = text(attr("symbol")).unwrap_or_else(|| name.clone());
            // a declaration with a symbol and no library is one the host provides, or else one of this process (the C
            // library's)
            let declared = attr("symbol").is_some() && data.regions.iter().all(|&r| module.region(r).blocks.is_empty());
            let lib = text(attr("lib"));
            if lib.is_none() && !declared {
                continue;
            }
            // a function the host registered under the symbol's name is that symbol: no library is looked in
            let provided = self.inner.functions.get(&symbol).map(|f| f.value().clone());
            if let Some(host) = provided
                && matches!(*host, Callable::Host(_) | Callable::FastHost { .. })
            {
                if name != symbol {
                    // (an earlier module may have declared it)
                    self.inner.functions.entry(name).or_insert(host);
                }
                continue;
            }
            let lib = lib.unwrap_or_else(|| "c".to_owned());
            // the heap and process-termination symbols are the VM's: never resolve real libc `malloc` or `exit`/`abort`
            if let Some(which) = runtime_intercept(&symbol) {
                if name == symbol {
                    continue;
                }
                let Some(AttrValue::Type(function_type, _)) = attr("function_type") else {
                    return Err(format!("`{name}`: no function type"));
                };
                let sig = Signature::of(ctx, *function_type, attr("variadic").is_some())
                    .map_err(|e| format!("`{name}`: {e}"))?;
                let address = runtime_address(which);
                if let Some(loader) = self.inner.loader.read().expect("not poisoned").clone() {
                    loader
                        .define(&name, address)
                        .map_err(|e| format!("`{name}`: {e}"))?;
                }
                self.inner.runtime.export(&name, address);
                out.push((name, address, sig, Some(which), None));
                continue;
            }
            // a function from a library says how it is called: a declaration is a promise about code the compiler cannot see
            let Some(convention) = text(attr("cc")) else {
                return Err(format!(
                    "`{name}`: an external function (`lib = \"{lib}\"`) names its calling convention, as in `attributes {{lib = \"{lib}\", cc = \"c\"}}`"
                ));
            };
            let cc = Cc::parse(Some(&convention))
                .map_err(|e| format!("`{name}`: {e}"))?;
            let Some(AttrValue::Type(function_type, _)) = attr("function_type") else {
                return Err(format!("`{name}`: no function type"));
            };
            let sig = Signature::of(ctx, *function_type, attr("variadic").is_some())
                .map_err(|e| format!("`{name}`: {e}"))?;
            if self.inner.foreign_refused.load(std::sync::atomic::Ordering::Relaxed) && !only_memory(&lib, &symbol) {
                let called = symbol.clone();
                // the helper a header's `static inline` function was compiled to is that function
                let called = called.strip_prefix("__dark_c_inline_").unwrap_or(&called).to_owned();
                let printing = symbol == "write" && is_c_library(&lib);
                // an earlier module may have declared it: one refusal is enough
                let _ = self.add_host_function_typed(&name, sig, move |args| {
                    match (printing, args) {
                        // what compile-time code prints: to standard error, standard output being an editor's channel
                        (true, [Value::Int(1 | 2), Value::Int(at), Value::Int(len)]) => {
                            // SAFETY: the VM's memory is this process's, and the program says these bytes are its own
                            let bytes = unsafe { std::slice::from_raw_parts(*at as usize as *const u8, (*len).max(0) as usize) };
                            std::io::Write::write_all(&mut std::io::stderr(), bytes).map_err(|e| e.to_string())?;
                            Ok(Value::Int(*len))
                        }
                        _ => Err(format!(
                            "`{called}` is C code, which checking does not run: build or run the program for it"
                        )),
                    }
                });
                continue;
            }
            let address = if library::is_object(&lib) {
                let loader = self.inner.loader.read().expect("not poisoned").clone();
                if let Some(loader) = loader {
                    loader
                        .load(&lib, &symbol)
                        .map_err(|e| format!("`{name}`: {e}"))?
                } else if lib.ends_with(".bc") {
                    let dylib = library::bitcode_fallback_dylib(&lib)
                        .map_err(|e| format!("`{name}`: {e}"))?;
                    self.inner
                        .libraries
                        .get(&dylib)?
                        .symbol(&symbol)
                        .map_err(|e| format!("`{name}`: {e}"))?
                } else {
                    return Err(format!(
                        "`{name}`: `{lib}` is not a dynamic library and this VM has no object loader (`set_object_loader`)"
                    ));
                }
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
            let int_attr = |a: Option<&AttrValue>| {
                let inner = match a? {
                    AttrValue::Typed { value, .. } => ctx.get_attr(*value)?,
                    other => other,
                };
                match inner {
                    AttrValue::Int(id, _) => module.integer(*id)?.to_i64(),
                    _ => None,
                }
            };
            let resource = if let Some(release) = text(attr("resource_release")) {
                let invalid = int_attr(attr("resource_invalid"));
                let arg_indices = text(attr("resource_args"))
                    .map(|s| resources::parse_arg_indices(&s))
                    .unwrap_or_else(|| vec![None]);
                Some(resources::ResourceSpec::Acquire {
                    release,
                    lib: lib.clone(),
                    label: symbol.clone(),
                    invalid,
                    arg_indices,
                })
            } else if let Some(idx) = int_attr(attr("resource_releases")) {
                Some(resources::ResourceSpec::Release {
                    arg_index: idx.max(0) as usize,
                })
            } else {
                None
            };
            out.push((name, address, sig, None, resource));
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
        self.inner.stubs.push(Stub { _closure: closure });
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
        self.fn_pointer(name)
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
                    let base = runtime.template_address(id).ok_or("no address")?;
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
            Callable::Host(_) | Callable::FastHost { .. } => match self.inner.host_sigs.get(name) {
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
        self.inner.stubs.push(Stub { _closure: closure });
        self.inner.c_pointers.insert(name.to_owned(), address);
        self.inner.fn_by_pointer.insert(address, name.to_owned());
        Ok(address)
    }

    /// A function pointer for `func.constant` / vtable relocations: returns a real C trampoline via
    /// [`Self::c_pointer`] when the signature is C-compatible, or a unique VM-internal handle for
    /// IR functions whose signature includes aggregate types (structs, tuples, enums, arrays).
    pub fn fn_pointer(&self, name: &str) -> Result<usize, String> {
        if let Ok(addr) = self.c_pointer(name) {
            return Ok(addr);
        }
        if let Some(done) = self.inner.ir_fn_pointers.get(name) {
            return Ok(*done);
        }
        if !self.inner.functions.contains_key(name) {
            return Err(format!("no function `{name}`"));
        }
        let address = *self
            .inner
            .ir_fn_pointers
            .entry(name.to_owned())
            .or_insert_with(|| {
                let idx = self.inner.ir_fn_tags.push(0u8);
                let addr = (&self.inner.ir_fn_tags[idx] as *const u8) as usize;
                self.inner.fn_by_pointer.insert(addr, name.to_owned());
                addr
            });
        Ok(address)
    }

    /// Resolves a function pointer address back to its VM function name when it was minted by this VM.
    pub fn fn_name_at(&self, address: usize) -> Option<String> {
        self.inner.fn_by_pointer.get(&address).map(|s| s.clone())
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
            Callable::Extern {
                direct: Some(which @ (RuntimeFn::Exit | RuntimeFn::Abort)),
                ..
            } => self.runtime_direct(*which, args),
            Callable::Extern { address, sig, resource, .. } => {
                self.call_extern(name, *address, sig, resource.as_ref(), args)
            }
            Callable::Host(f) | Callable::FastHost { fallback: f, .. } => f(args),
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
        if is_naked_func(unit, op) {
            let name = unit.module.get_ident(unit.module.op(op).sym_name);
            return Err(format!(
                "`{name}` has `cc = \"naked\"` and cannot be run in the VM (native code only)"
            ));
        }
        if let Some(c) = code.get() {
            return Ok(c.clone());
        }
        let built = Arc::new(code::FuncCode::build(&unit.ctx, &unit.module, op)?);
        Ok(code.get_or_init(|| built).clone())
    }

    /// The entry the runtime holds for a function (the hook of a JIT decides, or the runtime counts the call).
    fn entry_of(&self, id: FuncId) -> usize {
        // a debugger steps IR: native code (a JIT's entries) is never entered while one is installed
        if self.inner.debugging.load(std::sync::atomic::Ordering::Relaxed) || self.is_compile_time() {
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

    /// Calls a function by name and returns a structured [`CallOutcome`], distinguishing normal returns from
    /// intercepted `exit`/`_exit`/`_Exit`/`quick_exit`/`ExitProcess`/`abort` calls and runtime errors.
    pub fn call_isolated(&self, name: &str, args: &[Value]) -> CallOutcome {
        match self.call(name, args) {
            Ok(value) => CallOutcome::Return(value),
            Err(error) => match isolate::take_termination() {
                Some(Termination::Exit(code)) => CallOutcome::Exit(code),
                Some(Termination::Abort) => CallOutcome::Abort,
                None => CallOutcome::Error(error),
            },
        }
    }

    /// Calls a function by name. When the outermost call on a thread fails (a panic, an error), what it allocated and still has is marked as left by the stop:
    /// nothing is unwound, so the memory report says it apart from the program's own leaks.
    pub fn call(&self, name: &str, args: &[Value]) -> Result<Value, String> {
        let outermost = CALL_DEPTH.with(|d| d.replace(d.get() + 1)) == 0;
        if outermost {
            isolate::clear_termination();
        }
        let before = (outermost && !self.is_compile_time()).then(|| self.inner.heap.allocation_count());
        let result = self.call_inner(name, args);
        CALL_DEPTH.with(|d| d.set(d.get() - 1));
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
            Callable::Host(f) | Callable::FastHost { fallback: f, .. } => f(args),
            Callable::Extern {
                direct: Some(which @ (RuntimeFn::Exit | RuntimeFn::Abort)),
                ..
            } => self.runtime_direct(*which, args),
            Callable::Extern { address, sig, resource, .. } => {
                self.call_extern(name, *address, sig, resource.as_ref(), args)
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
                    let dbg_unit = debug::DebugUnit(Arc::clone(&unit));
                    let event = debug::StepEvent {
                        depth: acts.len(),
                        function: &acts.last().expect("running").name,
                        op: instr.op,
                        name: &instr.name,
                        block,
                        pc,
                        thread: debug::thread_key(),
                        regs: &live,
                        unit: &dbg_unit,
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
                    name: instr.name,
                    op_id: instr.op_id,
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
                let mut names: Vec<std::sync::Arc<str>> = Vec::with_capacity(acts.len().saturating_sub(1));
                while acts.len() > 1 {
                    let a = acts.pop().expect("more than one");
                    names.push(a.name);
                    regs.truncate(a.base);
                }
                if !names.is_empty() {
                    let cap = names.iter().map(|n| n.len() + 2).sum::<usize>() + e.len();
                    let mut out = String::with_capacity(cap);
                    for name in names.iter().rev() {
                        out.push_str(name);
                        out.push_str(": ");
                    }
                    out.push_str(&e);
                    e = out;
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
        if let Some(term) = trap.termination.clone() {
            isolate::set_termination(term);
        }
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
                        if module.op(o).op_id == crate::parser::ir::dialect::op_id::FuncOp::CALL {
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

    /// A runtime function called by the interpreter: dispatched directly without libffi marshaling (what the C entry does for native callers).
    fn runtime_direct(&self, which: RuntimeFn, args: &[Value]) -> Result<Value, String> {
        let arg = |i: usize| -> Result<usize, String> {
            Ok(args.get(i).ok_or("a missing argument")?.int()? as u64 as usize)
        };
        let heap = &self.inner.heap;
        let ptr = |p: *mut std::ffi::c_void| Value::Int(p as usize as i64);
        Ok(match which {
            // SAFETY: the program's pointers and length, as `memcpy` says (not the heap's business)
            RuntimeFn::Memcpy => ptr(unsafe {
                libc::memcpy(
                    arg(0)? as *mut std::ffi::c_void,
                    arg(1)? as *const std::ffi::c_void,
                    arg(2)?,
                )
            }),
            RuntimeFn::Malloc => ptr(heap.malloc(arg(0)?)),
            RuntimeFn::Calloc => ptr(heap.calloc(arg(0)?, arg(1)?)),
            RuntimeFn::AlignedAlloc => ptr(heap.aligned_alloc(arg(0)?, arg(1)?)),
            // SAFETY: the program's word, as `realloc` says
            RuntimeFn::Realloc => ptr(unsafe { heap.realloc(arg(0)? as *mut std::ffi::c_void, arg(1)?) }),
            // SAFETY: the program's pointer for the result, as `posix_memalign` says
            RuntimeFn::PosixMemalign => Value::Int(
                (unsafe {
                    heap.posix_memalign(arg(0)? as *mut *mut std::ffi::c_void, arg(1)?, arg(2)?)
                }) as u32 as i64,
            ),
            RuntimeFn::Free => {
                // SAFETY: the program's word, as `free` says
                unsafe { heap.free(arg(0)? as *mut std::ffi::c_void) };
                Value::Int(0)
            }
            // the test of a `memref` index in the code (`check-indices`) found it out of bounds: the error of the access, at the call that says so
            RuntimeFn::Index => {
                return Err(format!(
                    "index {} is out of bounds for dimension {} of size {}",
                    arg(0)? as i64,
                    arg(2)? as i64,
                    arg(1)? as i64
                ));
            }
            // (the interpreter does not run the code that calls these: it has its own check)
            RuntimeFn::Check | RuntimeFn::Bounds | RuntimeFn::Panic => Value::Int(0),
            RuntimeFn::Escape => Value::Int(0),
            RuntimeFn::Exit => {
                let code = args.first().and_then(|v| v.int().ok()).unwrap_or(0) as i32;
                isolate::set_termination(Termination::Exit(code));
                return Err(format!("program exited with code {code}"));
            }
            RuntimeFn::Abort => {
                isolate::set_termination(Termination::Abort);
                return Err("program aborted".to_owned());
            }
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
                if acts.len() >= max {
                    return Err(format!("calls nested deeper than {max}"));
                }
                if self.inner.bytecode.load(std::sync::atomic::Ordering::Relaxed)
                    && let Some(bc) = self.bc_for(&callable)
                    && let Some(result) = self.run_bc(&bc, &args)
                {
                    let value = result?;
                    return acts
                        .last_mut()
                        .expect("a caller")
                        .finish_call(regs, Some(value));
                }
                self.note_args(*id, &args);
                self.note_interpreted(&callee, unit, *op, code);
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
            } => self.runtime_direct(*which, &args),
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
fn runtime_table() -> [(&'static str, RuntimeFn, Vec<ffi::Kind>, ffi::Kind); 18] {
        use ffi::Kind;
        let word = Kind::Int {
            bits: 64,
            signed: false,
        };
        let i32_kind = Kind::Int {
            bits: 32,
            signed: true,
        };
        [
            (
                "__internal_dark_bounds",
                RuntimeFn::Bounds,
                vec![Kind::Ptr, Kind::Ptr, word, word, word],
                Kind::Void,
            ),
            (
                "__internal_dark_index",
                RuntimeFn::Index,
                vec![word, word, word, word],
                Kind::Void,
            ),
            (
                "__internal_dark_escape",
                RuntimeFn::Escape,
                vec![Kind::Ptr],
                Kind::Void,
            ),
            (
                "__internal_dark_check",
                RuntimeFn::Check,
                vec![Kind::Ptr, word, word, word],
                Kind::Void,
            ),
            (
                "__internal_dark_panic",
                RuntimeFn::Panic,
                vec![word, Kind::Ptr, word],
                Kind::Void,
            ),
            (
                "memcpy",
                RuntimeFn::Memcpy,
                vec![Kind::Ptr, Kind::Ptr, word],
                Kind::Ptr,
            ),
            ("malloc", RuntimeFn::Malloc, vec![word], Kind::Ptr),
            ("free", RuntimeFn::Free, vec![Kind::Ptr], Kind::Void),
            ("realloc", RuntimeFn::Realloc, vec![Kind::Ptr, word], Kind::Ptr),
            ("calloc", RuntimeFn::Calloc, vec![word, word], Kind::Ptr),
            (
                "aligned_alloc",
                RuntimeFn::AlignedAlloc,
                vec![word, word],
                Kind::Ptr,
            ),
            (
                "posix_memalign",
                RuntimeFn::PosixMemalign,
                vec![Kind::Ptr, word, word],
                i32_kind,
            ),
            ("exit", RuntimeFn::Exit, vec![i32_kind], Kind::Void),
            ("_exit", RuntimeFn::Exit, vec![i32_kind], Kind::Void),
            ("_Exit", RuntimeFn::Exit, vec![i32_kind], Kind::Void),
            ("quick_exit", RuntimeFn::Exit, vec![i32_kind], Kind::Void),
            ("ExitProcess", RuntimeFn::Exit, vec![i32_kind], Kind::Void),
            ("abort", RuntimeFn::Abort, vec![], Kind::Void),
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
    run_passes(ctx, module, pipeline)
}

/// Lowers a checked module for the VM, in place.
fn lower(ctx: &Arc<Context>, module: &mut Module) -> Result<(), String> {
    run_passes(ctx, module, VM_LOWER)
}

/// Cached host target specification (avoids re-probing CPU vector extensions on every VM module load).
fn host_target() -> &'static dark_lang_features::target::TargetSpec {
    static HOST: std::sync::OnceLock<dark_lang_features::target::TargetSpec> = std::sync::OnceLock::new();
    HOST.get_or_init(|| dark_lang_features::target::TargetSpec::host(true))
}

/// Cached standard DIL pass registry (avoids allocating ~85 boxed pass factories on every VM module load).
fn standard_pass_registry() -> &'static PassRegistry {
    static REG: std::sync::OnceLock<PassRegistry> = std::sync::OnceLock::new();
    REG.get_or_init(|| {
        let mut r = PassRegistry::new();
        register_standard(&mut r);
        r
    })
}

/// Runs the passes of `pipeline` on a module, in place.
fn run_passes(ctx: &Arc<Context>, module: &mut Module, pipeline: &str) -> Result<(), String> {
    // what fails here is printed by the caller: colored when it goes to a terminal
    let capture = StringConsumer::for_stderr();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let pipeline = Pipeline::parse(pipeline, standard_pass_registry()).map_err(|e| format!("{e}"))?;
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    if std::env::var_os("DARK_DIL_TIMING").is_some() {
        manager.instrument(crate::instrument::TimingHook::new());
    }
    if manager.run(ctx, module, &consumer, &codes).is_err() {
        return Err(capture.take());
    }
    // warnings of a run that succeeded
    eprint!("{}", capture.take());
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

/// Whether a `func.func` op carries `cc = "naked"`.
fn is_naked_func(unit: &Unit, op: OpId) -> bool {
    match unit_attr(unit, op, "cc") {
        Some(AttrValue::Str(s, _)) => unit.module.get_string(*s) == "naked",
        Some(AttrValue::Id(i, _)) => unit.module.get_ident(*i) == "naked",
        _ => false,
    }
}

/// The name of a function op of a unit.
fn name_of(unit: &Unit, op: OpId) -> &str {
    unit.module.get_ident(unit.module.op(op).sym_name)
}

#[cfg(test)]
mod tests;
