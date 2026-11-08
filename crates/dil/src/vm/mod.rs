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

pub mod boxed;
pub mod ffi;
pub mod library;

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use dashmap::DashMap;

use ffi::Signature;
use library::{Libraries, ObjectLoader};

use dark_lang_common::{
    lexer::source_manager::SourceManager,
    runtime::{FuncId, Runtime, Tier},
    value_store::SharedValueStores,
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
        passes::{LOWER, STANDARD, register_standard},
    },
};

/// What the entry cell holds for a function the VM interprets (not an address).
pub const IN_VM: usize = 1;
/// Calls nested deeper than this are an error, not a stack overflow (see [`Vm::set_max_depth`]; each level uses real stack, so run deep
/// programs on a thread with a big stack).
pub const MAX_DEPTH: usize = 256;

/// A value the VM computes with.
///
/// A value carries no type: the op that reads it says how to read it (`i32` or `i8`, signed or unsigned, `f16` or `f32`), and the op that
/// makes it normalises the result to its type. So an integer of up to 64 bits is the low `bits` of an `i64` (the bits above are ignored on
/// reading and zero on writing), a wider one is its two's complement pattern as a non-negative big integer, and a boolean is an `i1`.
/// Floats of up to 64 bits are an `f64` that has been rounded to the type (`f32`, `f16`, `bf16`: every op rounds), `f80` and `f128` are
/// big floats of 64 and 113 bits of precision (their exponent range is not emulated).
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    /// An integer wider than 64 bits (the pattern, `0 <= n < 2^bits`).
    Wide(Arc<rug::Integer>),
    /// A float wider than 64 bits (`f80`, `f128`).
    BigFloat(Arc<rug::Float>),
}

impl Value {
    pub fn int(&self) -> Result<i64, String> {
        match self {
            Value::Int(n) => Ok(*n),
            Value::Wide(_) => Err("expected an integer of up to 64 bits, got a wider one".into()),
            _ => Err("expected an integer, got a float".into()),
        }
    }

    pub fn float(&self) -> Result<f64, String> {
        match self {
            Value::Float(f) => Ok(*f),
            Value::BigFloat(_) => Err("expected a float of up to 64 bits, got a wider one".into()),
            _ => Err("expected a float, got an integer".into()),
        }
    }

    /// An integer of any width as a big integer (`Int` is read as signed).
    pub fn integer(&self) -> Result<rug::Integer, String> {
        match self {
            Value::Int(n) => Ok(rug::Integer::from(*n)),
            Value::Wide(w) => Ok((**w).clone()),
            _ => Err("expected an integer, got a float".into()),
        }
    }
}

pub mod num;

/// What an op does to the flow of its function.
#[derive(Debug)]
pub enum Flow {
    /// Go on with the next op.
    Next,
    /// Continue in `block` with these block arguments.
    Jump(BlockId, Vec<Value>),
    /// Leave the function.
    Return(Option<Value>),
}

/// The state of one running function: what a dialect reads and writes when it interprets an op.
pub struct VmFrame<'a> {
    /// The VM, for calls (`func.call`) and for the host.
    pub vm: &'a Vm,
    pub ctx: &'a Context,
    pub module: &'a Module,
    env: HashMap<ValueId, Value>,
}

impl VmFrame<'_> {
    /// The value of operand `i` of `op`.
    pub fn operand(&self, op: OpId, i: usize) -> Result<Value, String> {
        let used = self
            .module
            .op(op)
            .operands
            .get(i)
            .ok_or_else(|| format!("operand {i} is missing"))?;
        self.env
            .get(&used.value)
            .cloned()
            .ok_or_else(|| "a value used before it is set".to_owned())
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
        self.env.insert(result, value);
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

    fn int_of(&self, attr: &AttrValue) -> Option<i64> {
        match attr {
            AttrValue::Int(id, _) => self.module.get_int(*id).map(|n| n as i64),
            AttrValue::Bool(b, _) => Some(*b as i64),
            AttrValue::Typed { value, .. } => {
                self.ctx.get_attr(*value).and_then(|v| self.int_of(v))
            }
            _ => None,
        }
    }

    /// The type of result `i` of `op`.
    pub fn result_type(&self, op: OpId, i: usize) -> Result<crate::parser::ir::ids::TypeId, String> {
        let (result, _) = *self.module.op(op).results.get(i).ok_or_else(|| format!("result {i} is missing"))?;
        Ok(self.module.value(result).ty)
    }

    /// The type of operand `i` of `op`.
    pub fn operand_type(&self, op: OpId, i: usize) -> Result<crate::parser::ir::ids::TypeId, String> {
        let used = self.module.op(op).operands.get(i).ok_or_else(|| format!("operand {i} is missing"))?;
        Ok(self.module.value(used.value).ty)
    }

    /// The width of an integer type (`index` is the target's pointer width).
    pub fn int_bits(&self, ty: crate::parser::ir::ids::TypeId) -> Result<u32, String> {
        num::int_bits(self.ctx, ty, self.module.target.pointer_width()).ok_or_else(|| "expected an integer type (vectors and tensors are not interpreted)".to_owned())
    }

    /// An integer attribute of any size the IR keeps (a typed one too).
    pub fn attr_integer(&self, op: OpId, key: &str) -> Option<rug::Integer> {
        fn of(frame: &VmFrame<'_>, attr: &AttrValue) -> Option<rug::Integer> {
            match attr {
                AttrValue::Int(id, _) => frame.module.integer(*id).cloned(),
                AttrValue::Bool(b, _) => Some(rug::Integer::from(*b as i32)),
                AttrValue::Typed { value, .. } => frame.ctx.get_attr(*value).and_then(|v| of(frame, v)),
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
            .map(|u| {
                self.env
                    .get(&u.value)
                    .cloned()
                    .ok_or_else(|| "a value used before it is set".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Flow::Jump(target.block, args))
    }
}

type HostFn = Arc<dyn Fn(&[Value]) -> Result<Value, String> + Send + Sync>;
type CallHook = Arc<dyn Fn(FuncId) -> usize + Send + Sync>;

/// A compiled piece of IR, lowered for the VM.
struct Unit {
    ctx: Arc<Context>,
    module: Module,
}

enum Callable {
    /// IR the VM interprets, or native code once a JIT patched the entry. `sig` is its C signature when it has one.
    Ir {
        unit: Arc<Unit>,
        op: OpId,
        id: FuncId,
        sig: Option<Signature>,
        /// The boxed entry that interprets it (what its cell holds while it is in the VM); 0 when it has no boxed signature.
        stub: usize,
    },
    Host(HostFn),
    /// A function of a dynamic library, declared in IR with `lib = "..."`: the address `dlsym` found, called with the convention `cc` names.
    Extern {
        address: usize,
        sig: Signature,
        cc: Cc,
        stub: usize,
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
        &[("sysv", r::ffi_abi_FFI_UNIX64), ("unix64", r::ffi_abi_FFI_UNIX64), ("win64", r::ffi_abi_FFI_WIN64), ("gnuw64", r::ffi_abi_FFI_GNUW64)]
    }
    #[cfg(all(target_arch = "x86_64", windows))]
    {
        &[("win64", r::ffi_abi_FFI_WIN64), ("gnuw64", r::ffi_abi_FFI_GNUW64), ("sysv", r::ffi_abi_FFI_UNIX64), ("unix64", r::ffi_abi_FFI_UNIX64)]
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
        &[("sysv", r::ffi_abi_FFI_SYSV), ("aapcs64", r::ffi_abi_FFI_SYSV)]
    }
    #[cfg(target_arch = "arm")]
    {
        &[("sysv", r::ffi_abi_FFI_SYSV), ("vfp", r::ffi_abi_FFI_VFP)]
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64", target_arch = "arm")))]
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

struct StubData {
    vm: std::sync::Weak<Inner>,
    name: String,
    sig: Signature,
}

unsafe extern "C" fn stub_entry(_cif: &libffi::low::ffi_cif, _result: &mut (), args: *const *const std::ffi::c_void, data: &StubData) {
    // SAFETY: libffi calls this with the two pointer arguments of `void(RawValue*, RawValue*)`
    let (slots, ret) = unsafe { (*(*args as *const *mut boxed::RawValue), *(*args.add(1) as *const *mut boxed::RawValue)) };
    let outcome = (|| {
        let inner = data.vm.upgrade().ok_or("the VM is gone")?;
        let vm = Vm { inner };
        // SAFETY: the caller of a boxed entry passes one slot per parameter
        let values: Vec<Value> = data.sig.params.iter().enumerate().map(|(i, k)| boxed::from_raw(*k, unsafe { *slots.add(i) })).collect();
        let value = vm.run_entry(&data.name, &values)?;
        boxed::to_raw(data.sig.ret, &value)
    })();
    match outcome {
        // SAFETY: `ret` is the slot for the result
        Ok(raw) => unsafe { *ret = raw },
        Err(e) => {
            eprintln!("{}: {e}", data.name);
            unsafe { *ret = boxed::RawValue::default() };
        }
    }
}

struct Inner {
    runtime: Arc<Runtime>,
    functions: DashMap<String, Arc<Callable>>,
    hook: RwLock<Option<CallHook>>,
    libraries: Libraries,
    stubs: std::sync::Mutex<Vec<Stub>>,
    loader: RwLock<Option<Arc<dyn ObjectLoader>>>,
    max_depth: std::sync::atomic::AtomicUsize,
}

/// A VM context. Clone it to share it.
#[derive(Clone)]
pub struct Vm {
    inner: Arc<Inner>,
}

impl Default for Vm {
    fn default() -> Self {
        Vm::new()
    }
}

thread_local! {
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

impl Vm {
    pub fn new() -> Vm {
        Vm::with_runtime(Arc::new(Runtime::new()))
    }

    /// A VM over a runtime that something else shares (a JIT).
    pub fn with_runtime(runtime: Arc<Runtime>) -> Vm {
        Vm {
            inner: Arc::new(Inner {
                runtime,
                functions: DashMap::new(),
                hook: RwLock::new(None),
                libraries: Libraries::default(), stubs: Default::default(),
                loader: RwLock::new(None),
                max_depth: std::sync::atomic::AtomicUsize::new(MAX_DEPTH),
            }),
        }
    }

    pub fn runtime(&self) -> &Arc<Runtime> {
        &self.inner.runtime
    }

    /// Sees every call of an IR function; returns the entry to use (`IN_VM` to interpret it, or the address of native code).
    /// Without a hook the VM counts the call in the runtime and uses the runtime's entry.
    pub fn set_call_hook(&self, hook: impl Fn(FuncId) -> usize + Send + Sync + 'static) {
        *self.inner.hook.write().expect("not poisoned") = Some(Arc::new(hook));
    }

    /// The linker for static archives and object files (`lib = \"x.a\"`); see [`library::ObjectLoader`].
    pub fn set_object_loader(&self, loader: Arc<dyn ObjectLoader>) {
        *self.inner.loader.write().expect("not poisoned") = Some(loader);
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

    /// Compiles IR source, lowers it for the VM, and adds the functions it defines (those with a body); returns their names. May be called
    /// again and again: later source can call earlier functions, and a name defined twice is an error.
    ///
    /// A declaration with a `lib` attribute is an external function: the library is opened (`dlopen`), the symbol found (`dlsym`), and the address
    /// patched into the function's entry cell. Calls go through libffi with the declared signature. See [`library`].
    pub fn add_source(&self, source: &str, target: Option<&str>) -> Result<Vec<String>, String> {
        let (ctx, mut module) = compile_front(source, target)?;
        // externals are read before lowering: nothing calls a declaration that only exists to be patched, and dead code removal would drop it
        let externs = self.externs(&ctx, &module)?;
        lower(&ctx, &mut module)?;
        let unit = Arc::new(Unit { ctx, module });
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
        for (name, address, sig, cc) in externs {
            let id = self.inner.runtime.declare_function(&name)?;
            let stub = self.make_stub(&name, &sig)?;
            match self.inner.functions.entry(name.clone()) {
                dashmap::Entry::Occupied(_) => {
                    undo(&names);
                    return Err(format!("`{name}` is already defined"));
                }
                dashmap::Entry::Vacant(slot) => {
                    slot.insert(Arc::new(Callable::Extern { address, sig, cc, stub }));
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
                    slot.insert(Arc::new(Callable::Ir { unit: unit.clone(), op, id, sig, stub }));
                }
            }
            if self.inner.runtime.entry(id) == 0 {
                self.inner.runtime.set_entry(id, if stub != 0 { stub } else { IN_VM }, Tier::Vm);
            }
            names.push(name);
        }
        Ok(names)
    }

    /// The external functions a module declares: `(name, address, signature)`.
    fn externs(
        &self,
        ctx: &Arc<Context>,
        module: &Module,
    ) -> Result<Vec<(String, usize, Signature, Cc)>, String> {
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
            let cc = Cc::parse(text(attr("cc")).as_deref()).map_err(|e| format!("`{}`: {e}", module.get_ident(data.sym_name)))?;
            let Some(lib) = text(attr("lib")) else {
                continue;
            };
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
                self.inner
                    .libraries
                    .get(&lib)?
                    .symbol(&symbol)
                    .map_err(|e| format!("`{name}`: {e}"))?
            };
            let mut sig = sig;
            sig.abi = cc.abi();
            out.push((name, address, sig, cc));
        }
        Ok(out)
    }

    /// A boxed entry for `name`: a C function `void(RawValue*, RawValue*)` that runs it in this VM (see [`boxed`]). Lives as long as the VM.
    fn make_stub(&self, name: &str, sig: &Signature) -> Result<usize, String> {
        use libffi::middle::{Cif, Closure, Type};
        let data: &'static StubData = Box::leak(Box::new(StubData { vm: Arc::downgrade(&self.inner), name: name.to_owned(), sig: sig.clone() }));
        let closure = Closure::try_new(Cif::new(vec![Type::pointer(), Type::pointer()], Type::void()), stub_entry, data).map_err(|e| format!("{name}: {e:?}"))?;
        // SAFETY: the code pointer of a closure is a function with the prototype the cif describes
        let address = unsafe { *closure.instantiate_code_ptr::<usize>() };
        self.inner.stubs.lock().expect("not poisoned").push(Stub { _closure: closure });
        Ok(address)
    }

    /// Runs a function in this VM, whatever its cell says (what a boxed entry of the VM does).
    fn run_entry(&self, name: &str, args: &[Value]) -> Result<Value, String> {
        let callable = self.inner.functions.get(name).map(|c| c.clone()).ok_or_else(|| format!("no function `{name}`"))?;
        match &*callable {
            Callable::Ir { unit, op, .. } => self.interpret(name, unit, *op, args),
            Callable::Extern { address, sig, .. } => unsafe { ffi::call(*address, sig, args) },
            Callable::Host(f) => f(args),
        }
    }

    fn interpret(&self, name: &str, unit: &Unit, op: OpId, args: &[Value]) -> Result<Value, String> {
        let depth = DEPTH.with(|d| d.replace(d.get() + 1));
        let max = self.inner.max_depth.load(std::sync::atomic::Ordering::Relaxed);
        let result = if depth >= max { Err(format!("calls nested deeper than {max}")) } else { self.run(unit, op, args) };
        DEPTH.with(|d| d.set(depth));
        result.map_err(|e| format!("{name}: {e}"))
    }

    /// Calls a function by name.
    pub fn call(&self, name: &str, args: &[Value]) -> Result<Value, String> {
        let callable = self
            .inner
            .functions
            .get(name)
            .map(|c| c.clone())
            .ok_or_else(|| format!("no function `{name}`"))?;
        match &*callable {
            Callable::Host(f) => f(args),
            // SAFETY: the declaration's author wrote this signature for this symbol
            Callable::Extern { address, sig, .. } => unsafe { ffi::call(*address, sig, args) }.map_err(|e| format!("{name}: {e}")),
            Callable::Ir { unit, op, id, sig, stub } => {
                let hook = self.inner.hook.read().expect("not poisoned").clone();
                let entry = match hook {
                    Some(hook) => hook(*id),
                    None => {
                        self.inner.runtime.note_call(*id);
                        self.inner.runtime.entry(*id)
                    }
                };
                // the cell holds the VM's own entry (or nothing) while the function is interpreted, and a boxed entry of native code after
                if entry == *stub || entry <= IN_VM {
                    return self.interpret(name, unit, *op, args);
                }
                let sig = sig.as_ref().ok_or_else(|| format!("{name}: native code needs a signature of integers, floats and pointers"))?;
                // SAFETY: the entry is a boxed function of this signature (the JIT's `f$boxed`)
                unsafe { boxed::call(entry, sig, args) }.map_err(|e| format!("{name}: {e}"))
            }
        }
    }

    /// Interprets a function: each op is the business of its dialect.
    fn run(&self, unit: &Unit, func: OpId, args: &[Value]) -> Result<Value, String> {
        let module = &unit.module;
        let entry = *module
            .region(module.op(func).regions[0])
            .blocks
            .first()
            .ok_or("a function with no body")?;
        let mut frame = VmFrame {
            vm: self,
            ctx: &unit.ctx,
            module,
            env: HashMap::new(),
        };
        let mut block = entry;
        let mut pass: Vec<Value> = args.to_vec();
        'blocks: loop {
            let params = &module.block(block).args;
            if params.len() != pass.len() {
                return Err(format!(
                    "a block takes {} values, got {}",
                    params.len(),
                    pass.len()
                ));
            }
            for (param, value) in params.iter().zip(pass.drain(..)) {
                frame.env.insert(*param, value);
            }
            for op in module.block_ops(block).collect::<Vec<_>>() {
                let name = module.get_string(module.op(op).name);
                let dialect = module
                    .resolve_dialect(&unit.ctx, module.op(op).dialect)
                    .ok_or_else(|| format!("`{name}` belongs to no dialect"))?;
                match dialect.vm_exec(&mut frame, op)? {
                    None => {
                        return Err(format!(
                            "`{name}` has no interpretation in dialect `{}`",
                            dialect.name()
                        ));
                    }
                    Some(Flow::Next) => {}
                    Some(Flow::Jump(to, values)) => {
                        block = to;
                        pass = values;
                        continue 'blocks;
                    }
                    Some(Flow::Return(value)) => return Ok(value.unwrap_or(Value::Int(0))),
                }
            }
            return Err("a block does not end in a branch or a return".into());
        }
    }
}

/// Source to IR that passed the checks, not lowered yet; the diagnostics are the error.
fn compile_front(src: &str, target: Option<&str>) -> Result<(Arc<Context>, Module), String> {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let store = Arc::new(SharedValueStores::new());
    let source = Arc::new(SourceManager::from_string("<input>", src.to_owned()));
    let codes = dark_lang_diagnostics::code_registry();

    let buf = lex(store, source, consumer.clone(), codes.clone());
    let ctx = Arc::new(Context::new());
    let bump = dark_lang_adt::sync_bump::SyncBump::new();
    let parsed = parse_cst(ctx.clone(), &buf, &consumer, codes.clone(), &bump);
    let mut converted = convert(
        &ctx,
        Arc::new(buf),
        &parsed.cst,
        parsed.registry,
        &consumer,
        codes.clone(),
    );
    if parsed.has_error || converted.has_error {
        return Err(capture.take());
    }
    converted.module.target = match target {
        Some(t) => t.parse().map_err(|e| format!("{e}"))?,
        None => dark_lang_features::target::TargetSpec::host(true),
    };
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(&STANDARD.to_owned(), &registry).map_err(|e| format!("{e}"))?;
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    if manager
        .run(&ctx, &mut converted.module, &consumer, &codes)
        .is_err()
    {
        return Err(capture.take());
    }
    Ok((ctx, converted.module))
}

/// Lowers a checked module for the VM, in place.
fn lower(ctx: &Arc<Context>, module: &mut Module) -> Result<(), String> {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(LOWER, &registry).map_err(|e| format!("{e}"))?;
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

    #[test]
    fn source_is_added_and_called() {
        let vm = Vm::new();
        assert_eq!(vm.add_source(LOOP, None).unwrap(), ["sum_to"]);
        assert_eq!(vm.call("sum_to", &[Value::Int(100)]), Ok(Value::Int(5050)));
        assert!(vm.call("nope", &[]).is_err());
    }

    #[test]
    fn later_source_calls_earlier_functions_and_names_are_unique() {
        let vm = Vm::new();
        vm.add_source(LOOP, None).unwrap();
        vm.add_source("func.func private @sum_to(i64) -> i64\nfunc.func @twice(%n: i64) -> i64 {\n %a = func.call @sum_to(%n) : (i64) -> i64\n %b = arith.addi %a, %a : i64\n func.return %b : i64\n}", None).unwrap();
        assert_eq!(vm.call("twice", &[Value::Int(10)]), Ok(Value::Int(110)));
        assert!(
            vm.add_source(LOOP, None)
                .unwrap_err()
                .contains("already defined")
        );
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
        vm.add_source("func.func private @note(i64) -> i64\nfunc.func @go(%a: i64) -> i64 {\n %r = func.call @note(%a) : (i64) -> i64\n func.return %r : i64\n}", None).unwrap();
        assert_eq!(vm.call("go", &[Value::Int(4)]), Ok(Value::Int(40)));
        assert_eq!(*seen.lock().unwrap(), [4]);
        assert!(vm.add_host_function("note", |_| Ok(Value::Int(0))).is_err());
    }

    #[test]
    fn runaway_recursion_is_an_error() {
        let vm = Vm::new();
        vm.set_max_depth(50);
        vm.add_source("func.func @f(%n: i64) -> i64 {\n %r = func.call @f(%n) : (i64) -> i64\n func.return %r : i64\n}", None).unwrap();
        assert!(
            vm.call("f", &[Value::Int(1)])
                .unwrap_err()
                .contains("deeper")
        );
    }

    #[test]
    fn the_hook_chooses_the_entry() {
        // a boxed entry: reads one slot, writes a slot
        unsafe extern "C" fn native_answer(args: *mut boxed::RawValue, ret: *mut boxed::RawValue) {
            unsafe { (*ret).lo = (*args).lo * 1000 };
        }
        let vm = Vm::new();
        vm.add_source(LOOP, None).unwrap();
        let own = vm.runtime().entry(vm.function_id("sum_to").unwrap());
        let on = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = on.clone();
        vm.set_call_hook(move |_| if flag.load(std::sync::atomic::Ordering::Relaxed) { native_answer as usize } else { own });
        assert_eq!(vm.call("sum_to", &[Value::Int(3)]), Ok(Value::Int(6)));
        on.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(vm.call("sum_to", &[Value::Int(3)]), Ok(Value::Int(3000)));
    }

    #[test]
    fn an_op_without_an_interpretation_is_reported() {
        let vm = Vm::new();
        vm.add_source("func.func @f(%a: i64) -> i64 {\n %r = arith.ceildivsi %a, %a : i64\n func.return %r : i64\n}", None).unwrap();
        assert!(
            vm.call("f", &[Value::Int(1)])
                .unwrap_err()
                .contains("no interpretation")
        );
    }

    #[test]
    fn a_declared_library_function_is_opened_and_called() {
        let vm = Vm::new();
        let text = vm.add_data("text", b"hello, dlopen\0").unwrap();
        vm.add_source(
            "func.func private @strlen(ptr) -> i64 attributes {lib = \"c\"}\n\
             func.func private @abs(i32) -> i32 attributes {lib = \"c\"}\n\
             func.func private @cos(f64) -> f64 attributes {lib = \"m\"}\n\
             func.func @len(%p: ptr) -> i64 {\n %n = func.call @strlen(%p) : (ptr) -> i64\n func.return %n : i64\n}",
            None,
        )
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
            "func.func private @snprintf(ptr, i64, ptr) -> i32 attributes {lib = \"c\", variadic}",
            None,
        )
        .unwrap();
        let written = vm
            .call(
                "snprintf",
                &[out.clone(), Value::Int(64), format, Value::Int(12), Value::Int(34)],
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
                "func.func private @f(i32) -> i32 attributes {lib = \"nosuchlib_xyz\"}",
                None
            )
            .unwrap_err()
            .contains("nosuchlib_xyz")
        );
        assert!(
            vm.add_source(
                "func.func private @nosuchsym_xyz(i32) -> i32 attributes {lib = \"c\"}",
                None
            )
            .unwrap_err()
            .contains("nosuchsym_xyz")
        );
        assert!(
            vm.add_source(
                "func.func private @g(i32) -> i32 attributes {lib = \"c\", symbol = \"abs\"}",
                None
            )
            .is_ok()
        );
        assert_eq!(vm.call("g", &[Value::Int(-3)]), Ok(Value::Int(3)));
    }

    fn run(source: &str, name: &str, args: &[Value]) -> Result<Value, String> {
        let vm = Vm::new();
        vm.add_source(source, None)?;
        vm.call(name, args)
    }

    #[test]
    fn integers_wrap_at_their_own_width() {
        let add = "func.func @f(%a: i32, %b: i32) -> i32 {\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}";
        // 2^31 - 1 + 1 wraps to the pattern of -2^31
        assert_eq!(run(add, "f", &[Value::Int(i32::MAX as i64), Value::Int(1)]), Ok(Value::Int(0x8000_0000)));
        let less = "func.func @f(%a: i32, %b: i32) -> i1 {\n %r = arith.addi %a, %b : i32\n %z = arith.constant 0 : i32\n %c = arith.cmpi slt, %r, %z : i32\n func.return %c : i1\n}";
        assert_eq!(run(less, "f", &[Value::Int(i32::MAX as i64), Value::Int(1)]), Ok(Value::Int(1)), "negative as signed");
        let narrow = "func.func @f(%a: i8, %b: i8) -> i8 {\n %r = arith.addi %a, %b : i8\n func.return %r : i8\n}";
        assert_eq!(run(narrow, "f", &[Value::Int(200), Value::Int(100)]), Ok(Value::Int(44)));
        let unsigned = "func.func @f(%a: i8, %b: i8) -> i1 {\n %c = arith.cmpi ult, %a, %b : i8\n func.return %c : i1\n}";
        assert_eq!(run(unsigned, "f", &[Value::Int(100), Value::Int(200)]), Ok(Value::Int(1)));
        // -56 is the pattern of 200 in i8: the high bits the caller left are ignored
        assert_eq!(run(unsigned, "f", &[Value::Int(100), Value::Int(-56)]), Ok(Value::Int(1)));
        let signed_div = "func.func @f(%a: i8, %b: i8) -> i8 {\n %r = arith.divsi %a, %b : i8\n func.return %r : i8\n}";
        assert_eq!(run(signed_div, "f", &[Value::Int(-100), Value::Int(7)]), Ok(Value::Int((-14i8) as u8 as i64)));
        assert!(run(signed_div, "f", &[Value::Int(1), Value::Int(0)]).unwrap_err().contains("zero"));
        assert!(run(signed_div, "f", &[Value::Int(-128), Value::Int(-1)]).unwrap_err().contains("overflow"));
        let shift = "func.func @f(%a: i8, %b: i8) -> i8 {\n %r = arith.shli %a, %b : i8\n func.return %r : i8\n}";
        assert_eq!(run(shift, "f", &[Value::Int(0x81), Value::Int(1)]), Ok(Value::Int(2)));
        assert!(run(shift, "f", &[Value::Int(1), Value::Int(8)]).is_err());
    }

    #[test]
    fn integers_wider_than_64_bits_work() {
        // 2^64 * 2^63 = 2^127: the pattern of the smallest i128, a wide value
        let mul = "func.func @f() -> i128 {\n %a = arith.constant 18446744073709551616 : i128\n %b = arith.constant 9223372036854775808 : i128\n %r = arith.muli %a, %b : i128\n func.return %r : i128\n}";
        assert_eq!(run(mul, "f", &[]), Ok(Value::Wide(Arc::new(rug::Integer::from(1) << 127))));
        // as signed it is negative: 2^127 < 0
        let sign = "func.func @f() -> i1 {\n %a = arith.constant 18446744073709551616 : i128\n %b = arith.constant 9223372036854775808 : i128\n %r = arith.muli %a, %b : i128\n %z = arith.constant 0 : i128\n %c = arith.cmpi slt, %r, %z : i128\n func.return %c : i1\n}";
        assert_eq!(run(sign, "f", &[]), Ok(Value::Int(1)));
        // 2^200 + 2^200 in 256 bits, then truncated to 8 bits is 0, and shifted down by 199 is 2
        let big = format!("func.func @f() -> i256 {{\n %a = arith.constant {} : i256\n %r = arith.addi %a, %a : i256\n func.return %r : i256\n}}", rug::Integer::from(1) << 200);
        assert_eq!(run(&big, "f", &[]), Ok(Value::Wide(Arc::new(rug::Integer::from(1) << 201))));
        let shifted = format!("func.func @f() -> i8 {{\n %a = arith.constant {} : i256\n %s = arith.constant 199 : i256\n %r = arith.shrui %a, %s : i256\n %t = arith.trunci %r : i256 to i8\n func.return %t : i8\n}}", rug::Integer::from(1) << 200);
        assert_eq!(run(&shifted, "f", &[]), Ok(Value::Int(2)));
        // widening keeps the sign for extsi and not for extui
        let ext = "func.func @f(%a: i8) -> i128 {\n %r = arith.extsi %a : i8 to i128\n func.return %r : i128\n}";
        assert_eq!(run(ext, "f", &[Value::Int(-1)]), Ok(Value::Wide(Arc::new((rug::Integer::from(1) << 128) - 1))));
        let extu = "func.func @f(%a: i8) -> i128 {\n %r = arith.extui %a : i8 to i128\n func.return %r : i128\n}";
        assert_eq!(run(extu, "f", &[Value::Int(-1)]), Ok(Value::Wide(Arc::new(rug::Integer::from(255)))));
    }

    #[test]
    fn a_constant_that_does_not_fit_is_an_error_not_a_truncation() {
        let source = "func.func @f() -> i8 {\n %a = arith.constant 300 : i8\n func.return %a : i8\n}";
        // either the checker or the VM refuses it; nothing may return 44
        let outcome = run(source, "f", &[]);
        assert!(outcome.is_err(), "{outcome:?}");
    }

    #[test]
    fn floats_round_to_their_own_type() {
        let f32_add = "func.func @f() -> f32 {\n %a = arith.constant 16777216.0 : f32\n %b = arith.constant 1.0 : f32\n %r = arith.addf %a, %b : f32\n func.return %r : f32\n}";
        assert_eq!(run(f32_add, "f", &[]), Ok(Value::Float(16777216.0)), "2^24 + 1 is not an f32");
        let f64_add = f32_add.replace("f32", "f64");
        assert_eq!(run(&f64_add, "f", &[]), Ok(Value::Float(16777217.0)));
        let f16_mul = "func.func @f() -> f16 {\n %a = arith.constant 60000.0 : f16\n %b = arith.constant 2.0 : f16\n %r = arith.mulf %a, %b : f16\n func.return %r : f16\n}";
        assert_eq!(run(f16_mul, "f", &[]), Ok(Value::Float(f64::INFINITY)), "f16 overflows at 65504");
        let tenth = "func.func @f() -> f32 {\n %a = arith.constant 0.1 : f32\n func.return %a : f32\n}";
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
        let nan = |predicate: &str| format!("func.func @f() -> i1 {{\n %z = arith.constant 0.0 : f64\n %n = arith.divf %z, %z : f64\n %c = arith.cmpf {predicate}, %n, %n : f64\n func.return %c : i1\n}}");
        assert_eq!(run(&nan("oeq"), "f", &[]), Ok(Value::Int(0)));
        assert_eq!(run(&nan("ueq"), "f", &[]), Ok(Value::Int(1)));
        assert_eq!(run(&nan("uno"), "f", &[]), Ok(Value::Int(1)));
        assert_eq!(run(&nan("ord"), "f", &[]), Ok(Value::Int(0)));
        let to_int = "func.func @f(%x: f64) -> i32 {\n %r = arith.fptosi %x : f64 to i32\n func.return %r : i32\n}";
        assert_eq!(run(to_int, "f", &[Value::Float(3.99)]), Ok(Value::Int(3)));
        assert_eq!(run(to_int, "f", &[Value::Float(-3.99)]), Ok(Value::Int(0xFFFF_FFFD)));
        assert!(run(to_int, "f", &[Value::Float(3e10)]).is_err());
        let to_float = "func.func @f(%x: i64) -> f32 {\n %r = arith.sitofp %x : i64 to f32\n func.return %r : f32\n}";
        assert_eq!(run(to_float, "f", &[Value::Int(16777217)]), Ok(Value::Float(16777216.0)));
    }

    #[test]
    fn external_functions_name_their_calling_convention() {
        let vm = Vm::new();
        vm.add_source(
            "func.func private @labs(i64) -> i64 attributes {lib = \"c\", cc = \"c\"}\n\
             func.func private @llabs(i64) -> i64 attributes {lib = \"c\", cc = \"sysv\"}\n\
             func.func private @imaxabs(i64) -> i64 attributes {lib = \"c\"}",
            None,
        )
        .unwrap();
        for f in ["labs", "llabs", "imaxabs"] {
            assert_eq!(vm.call(f, &[Value::Int(-9)]), Ok(Value::Int(9)), "{f}");
        }
        // a convention this target does not have, and one that does not exist, are errors that list what there is
        let error = vm.add_source("func.func private @a(i64) -> i64 attributes {lib = \"c\", cc = \"stdcall64\"}", None).unwrap_err();
        assert!(error.contains("stdcall64") && error.contains("have: c, dark"), "{error}");
    }

    #[test]
    fn a_function_is_called_through_its_cell_like_native_code_would() {
        // the cell of an interpreted function holds a boxed entry: call it the way a JIT's code does
        let vm = Vm::new();
        vm.add_source(LOOP, None).unwrap();
        let id = vm.function_id("sum_to").unwrap();
        let entry = vm.runtime().entry(id);
        assert!(entry > IN_VM);
        let mut slots = [boxed::RawValue { lo: 100, hi: 0 }, boxed::RawValue::default()];
        let mut ret = boxed::RawValue::default();
        unsafe { std::mem::transmute::<usize, boxed::BoxedFn>(entry)(slots.as_mut_ptr(), &mut ret) };
        assert_eq!(ret.lo, 5050);
        // an external function's cell is a boxed entry too
        vm.add_source("func.func private @labs(i64) -> i64 attributes {lib = \"c\"}", None).unwrap();
        let entry = vm.runtime().entry(vm.runtime().declare_function("labs").unwrap());
        slots[0].lo = (-7i64) as u64;
        unsafe { std::mem::transmute::<usize, boxed::BoxedFn>(entry)(slots.as_mut_ptr(), &mut ret) };
        assert_eq!(ret.lo, 7);
    }
}
