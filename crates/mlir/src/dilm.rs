//! `.dilm` files with MLIR items: what a build that is optimized writes, and what the JIT of a program that imports one reads.
//!
//! The container (index, hashes, references, digest) is `dark_lang_dil::parser::ir::dilm`; this is the codec of the items. An item is the function (and
//! what is nested in it) as an MLIR module, *before* the lowering to the `llvm` dialect, as MLIR's bytecode: the program that imports it has its own
//! pass pipeline, so what is stored is what MLIR can still optimize. The module of an item defines the item and only declares the other functions of
//! the file, so it is read apart from them and the JIT joins them by name.
//!
//! * Writing ([`write`]): the functions of the module are compiled by the MLIR path ([`crate::frontend`]), each built alone ([`crate::build::build_functions`]),
//!   and written with `mlirOperationWriteBytecode`. What has no MLIR form stays IR in the same file: a generic function (the importer makes its instances),
//!   and what is not a function.
//! * Reading ([`read`]): the items reached from the roots (and what they refer to) are parsed back, and their symbols are renamed to the importer's
//!   (`inc` is `lib::inc` when the file is imported as `lib`, which is the name the program's own `@lib::@inc` has after `flatten-symbols`).
//!   [`add_to_jit`] lowers them and adds them to an [`OrcJit`].
//!
//! * Static data (`llvm.mlir.global`, `memref.global`) is an item too: a small record of its bytes, alignment and constness (not MLIR's bytecode: the data lives
//!   in the shared [`Runtime`], the modules that use it only declare the symbol). Reading registers it once under `alias::name` and publishes it to the JIT.
//! * [`Imports`] holds the files a program imports by alias and loads, on demand and once, exactly the items the program declares and the ones those reach.
//!
//! Bytecode is binary: this does not parse text (see `no_text_is_parsed`, which watches `build.rs`, `jit.rs` and `orc.rs`).

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use dark_lang_common::runtime::Runtime;

use dark_lang_dil::parser::ir::{
    attr::AttrValue,
    context::Context as DilContext,
    dilm::{DilmError, DilmFile, Payload},
    module::Module as DilModule,
};
use melior::{
    Context,
    ir::{
        BlockLike, Module,
        attribute::{AttributeLike, StringAttribute},
        operation::OperationLike,
    },
};

use crate::{build, frontend, jit, orc::OrcJit};

/// The bytes MLIR writes for a module.
fn bytecode(module: &Module) -> Result<Vec<u8>, String> {
    unsafe extern "C" fn sink(piece: mlir_sys::MlirStringRef, out: *mut c_void) {
        // SAFETY: `out` is the `Vec` below, alive for the whole call, and MLIR gives a pointer and a length that are valid for the call
        let out = unsafe { &mut *(out as *mut Vec<u8>) };
        if piece.length > 0 {
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(piece.data as *const u8, piece.length) });
        }
    }
    let mut out: Vec<u8> = Vec::new();
    // SAFETY: the module is alive; the callback only appends to `out`
    unsafe { mlir_sys::mlirOperationWriteBytecode(module.as_operation().to_raw(), Some(sink), &mut out as *mut Vec<u8> as *mut c_void) };
    if out.is_empty() {
        return Err("MLIR wrote no bytecode".into());
    }
    Ok(out)
}

/// The symbols (functions) of a module that are defined or declared at its top level.
fn symbols<'c, 'a>(module: &'a Module<'c>) -> Vec<(String, melior::ir::operation::OperationRef<'c, 'a>)> {
    let mut out = Vec::new();
    let body = module.body();
    let mut op = body.first_operation();
    while let Some(o) = op {
        op = o.next_in_block();
        if let Ok(attr) = o.attribute("sym_name") {
            if let Ok(name) = StringAttribute::try_from(attr) {
                out.push((name.value().to_owned(), o));
            }
        }
    }
    out
}

/// Writes the top-level symbols of `module` as a `.dilm` file of MLIR items. `ctx` is the context `module` was made in.
pub fn write(context: &Context, ctx: &Arc<DilContext>, module: &DilModule) -> Result<Vec<u8>, DilmError> {
    let mut compiled_module = module.clone();
    compiled_module.target = dark_lang_features::target::TargetSpec::host(true);
    let compiled = frontend::compile_module(ctx.clone(), compiled_module).map_err(DilmError::Unsupported)?;
    let defined: Vec<String> = {
        let m = &compiled.module;
        m.block_ops(m.module_block())
            .filter(|&op| m.get_string(m.op(op).name) == "func.func" && m.op(op).regions.iter().any(|&r| !m.region(r).blocks.is_empty()))
            .map(|op| m.get_ident(m.op(op).sym_name).to_owned())
            .collect()
    };
    // the static data the module defines, written as the items that define it
    let statics = build::static_data(context, &compiled).map_err(DilmError::Unsupported)?;
    dark_lang_dil::parser::ir::dilm::write_with(ctx, module, Payload::Mlir, &mut |op| {
        let data = module.op(op);
        if is_global(module.get_string(data.name)) {
            let name = module.get_ident(data.sym_name);
            return Ok(statics.iter().find(|d| d.name == name).map(data_record));
        }
        // a function that is not generic has the MLIR form; the rest stays IR
        let generic = {
            let key = module.keys.generics;
            matches!(ctx.get_attr(data.attrs).as_deref(), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key))
        };
        if module.get_string(data.name) != "func.func" || generic {
            return Ok(None);
        }
        let name = module.get_ident(data.sym_name);
        let prefix = format!("{name}::");
        let only: HashSet<String> = defined.iter().filter(|f| *f == name || f.starts_with(&prefix)).cloned().collect();
        if only.is_empty() {
            return Ok(None);
        }
        let built = build::build_functions(context, &compiled, None, &only, false).map_err(DilmError::Unsupported)?;
        bytecode(&built).map(Some).map_err(DilmError::Unsupported)
    })
}

/// What an item of an MLIR file holds once it is read.
pub enum Read<'c> {
    /// A function (and what is nested in it), before the lowering to `llvm`, its symbols renamed to `alias::name`.
    Code(Module<'c>),
    /// A global: bytes, alignment and whether it is constant.
    Data(DataItem),
}

/// The bytes of a static datum an item holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataItem {
    pub bytes: Vec<u8>,
    pub align: usize,
    pub constant: bool,
}

fn is_global(op_name: &str) -> bool {
    matches!(op_name, "llvm.mlir.global" | "memref.global")
}

const DATA_MAGIC: &[u8; 4] = b"DLDT";

/// The bytes of a global as an item: magic, flags (1 = constant), alignment and length as u64 little endian, the bytes.
fn data_record(d: &dark_lang_dil::parser::ir::mlir::MlirData) -> Vec<u8> {
    let mut out = Vec::with_capacity(21 + d.bytes.len());
    out.extend_from_slice(DATA_MAGIC);
    out.push(u8::from(d.constant));
    out.extend_from_slice(&(d.align as u64).to_le_bytes());
    out.extend_from_slice(&(d.bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&d.bytes);
    out
}

fn parse_data(bytes: &[u8]) -> Option<DataItem> {
    let rest = bytes.strip_prefix(DATA_MAGIC)?;
    let (&flags, rest) = rest.split_first()?;
    let align = u64::from_le_bytes(rest.get(..8)?.try_into().ok()?) as usize;
    let len = u64::from_le_bytes(rest.get(8..16)?.try_into().ok()?) as usize;
    let bytes = rest.get(16..)?;
    (bytes.len() == len).then(|| DataItem { bytes: bytes.to_vec(), align, constant: flags & 1 == 1 })
}

/// The items of `file` that are reached from `roots` (and what they refer to) and that `done` does not say are loaded already: functions as MLIR modules
/// with their symbols renamed to `alias::name` (before the lowering to `llvm`), globals as their bytes. The names are the items', in the order they were
/// reached. An item that holds IR (a generic function) is not here: the importing program links it as IR (`Module::link_dilm`).
pub fn read_items<'c>(
    context: &'c Context,
    file: &DilmFile,
    roots: &[&str],
    alias: &str,
    done: &mut dyn FnMut(&str) -> bool,
) -> Result<Vec<(String, Read<'c>)>, String> {
    let names: HashSet<&str> = file.items().iter().map(|i| i.name.as_str()).collect();
    let mut want: std::collections::VecDeque<String> = roots.iter().map(|r| (*r).to_owned()).collect();
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    while let Some(name) = want.pop_front() {
        if !seen.insert(name.clone()) {
            continue;
        }
        let Some(item) = file.item(&name) else { continue };
        // (what was loaded before brought what it reaches)
        if done(&name) {
            continue;
        }
        want.extend(item.deps.iter().cloned());
        if item.payload != Payload::Mlir {
            continue;
        }
        let bytes = file.item_bytes(item);
        if bytes.starts_with(DATA_MAGIC) {
            let data = parse_data(bytes).ok_or_else(|| format!("the data of `{name}` is damaged"))?;
            out.push((name, Read::Data(data)));
            continue;
        }
        // SAFETY: the buffer is alive for the call; the context is the one the module is made in
        let raw = unsafe {
            mlir_sys::mlirModuleCreateParse(context.to_raw(), mlir_sys::MlirStringRef { data: bytes.as_ptr() as *const _, length: bytes.len() })
        };
        if raw.ptr.is_null() {
            return Err(format!("MLIR could not read the bytecode of `{name}`"));
        }
        // SAFETY: a module MLIR just made, owned here
        let mut module = unsafe { Module::from_raw(raw) };
        rename(context, &mut module, &names, alias);
        out.push((name, Read::Code(module)));
    }
    Ok(out)
}

/// The functions of `file` reached from `roots`, as [`read_items`] (the globals are not in the result: see [`Imports`] for what registers them).
pub fn read<'c>(context: &'c Context, file: &DilmFile, roots: &[&str], alias: &str) -> Result<Vec<(String, Module<'c>)>, String> {
    Ok(read_items(context, file, roots, alias, &mut |_| false)?
        .into_iter()
        .filter_map(|(name, item)| match item {
            Read::Code(m) => Some((name, m)),
            Read::Data(_) => None,
        })
        .collect())
}

/// Gives the functions of `module` that are items of the file (or are inside one: `item::inner`) the name `alias::name`, in the module and in what
/// refers to them.
fn rename(context: &Context, module: &mut Module, items: &HashSet<&str>, alias: &str) {
    let renames: Vec<(String, String)> = symbols(module)
        .into_iter()
        .filter(|(name, _)| items.contains(name.split("::").next().unwrap_or(name)))
        .map(|(name, _)| {
            let new = format!("{alias}::{name}");
            (name, new)
        })
        .collect();
    for (old, new) in &renames {
        let (old_ref, new_ref) = (string_ref(old), string_ref(new));
        let root = module.as_operation().to_raw();
        // SAFETY: the strings and the module are alive for the calls; the symbol is renamed first in its uses, then in its definition
        unsafe {
            mlir_sys::mlirSymbolTableReplaceAllSymbolUses(old_ref, new_ref, root);
        }
        for (name, op) in symbols(module) {
            if &name == old {
                let attr = StringAttribute::new(context, new);
                // SAFETY: the operation is in the module, alive; the attribute is of the same context
                unsafe { mlir_sys::mlirOperationSetAttributeByName(op.to_raw(), string_ref("sym_name"), attr.to_raw()) };
            }
        }
    }
}

fn string_ref(text: &str) -> mlir_sys::MlirStringRef {
    mlir_sys::MlirStringRef { data: text.as_ptr() as *const _, length: text.len() }
}

/// Reads the items reached from `roots` ([`read_items`]), registers the globals in `runtime` (once), lowers each function to the `llvm` dialect and adds it to
/// `jit_` (optimized with `level`). Returns the names of the items that were added. For a program that names what it imports, see [`Imports`].
pub fn add_to_jit(
    jit_: &OrcJit,
    runtime: &Runtime,
    context: &Context,
    file: &DilmFile,
    roots: &[&str],
    alias: &str,
    level: u8,
) -> Result<Vec<String>, String> {
    let mut added = Vec::new();
    for (name, item) in read_items(context, file, roots, alias, &mut |_| false)? {
        add_item(jit_, runtime, context, &format!("{alias}::{name}"), item, level)?;
        added.push(name);
    }
    jit_.publish(runtime)?;
    Ok(added)
}

/// Defines the global `full` (`alias::name`) in the runtime unless something did already.
fn define_data(runtime: &Runtime, full: &str, d: &DataItem) -> Result<(), String> {
    // (the name is claimed by whoever adds it first, so a global that several modules mention, or that the VM put there, is one)
    if runtime.lookup(full).is_some() {
        return Ok(());
    }
    let align = d.align.max(1);
    if d.constant {
        match runtime.add_data(full, &d.bytes, align) {
            Ok(_) => {}
            // another thread was first
            Err(_) if runtime.lookup(full).is_some() => {}
            Err(e) => return Err(e),
        }
    } else {
        match runtime.add_zeroed(full, d.bytes.len(), align) {
            Ok(id) => {
                // SAFETY: just created, and nothing else has the address until the name is published to the JIT
                unsafe { std::ptr::copy_nonoverlapping(d.bytes.as_ptr(), runtime.data_address(id).ok_or("no address")? as *mut u8, d.bytes.len()) };
            }
            Err(_) if runtime.lookup(full).is_some() => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn add_item(jit_: &OrcJit, runtime: &Runtime, context: &Context, full: &str, item: Read, level: u8) -> Result<(), String> {
    match item {
        Read::Data(d) => define_data(runtime, full, &d),
        Read::Code(mut module) => {
            jit::lower(context, &mut module)?;
            jit_.add_module_unlinked(&module, level)
        }
    }
}

/// The files a program imports, by alias, and what has been taken from them: the items the program declares are read, lowered and added to the JIT the first
/// time and never again, so a library costs what the program uses of it.
///
/// Thread safe and idempotent: loading is serialized, so the tiering thread that compiles a function and the thread that asks for another may both name
/// `lib::f`, and the second finds it loaded. [`Imports::attach`] makes the JIT call [`Imports::load_for`] on every module it is given.
pub struct Imports {
    files: Vec<(String, DilmFile)>,
    runtime: Arc<Runtime>,
    level: u8,
    state: Mutex<Loaded>,
}

#[derive(Default)]
struct Loaded {
    /// `alias::name` of every item read, in order (the loads).
    names: Vec<String>,
    seen: HashSet<String>,
}

impl Imports {
    /// No files yet. The globals the files hold are put in `runtime`; what is loaded is optimized with `level`.
    pub fn new(runtime: Arc<Runtime>, level: u8) -> Imports {
        Imports { files: Vec::new(), runtime, level, state: Mutex::new(Loaded::default()) }
    }

    /// Imports `file` as `alias` (the name its items have in the program: `alias::name`).
    pub fn add(&mut self, alias: &str, file: DilmFile) {
        self.files.push((alias.to_owned(), file));
    }

    /// The items read so far (`alias::name`), in the order they were read.
    pub fn loaded(&self) -> Vec<String> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).names.clone()
    }

    /// Reads the items named (`alias::name`, or `alias::item::inner`) and what they reach, except what was read already; adds them to `jit_`. Names that are
    /// not an item of an imported file are ignored. Returns the items read now.
    pub fn load(&self, context: &Context, jit_: &OrcJit, names: &[&str]) -> Result<Vec<String>, String> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut now = Vec::new();
        for (alias, file) in &self.files {
            let prefix = format!("{alias}::");
            let roots: Vec<&str> =
                names.iter().filter_map(|n| n.strip_prefix(&prefix)).map(|rest| rest.split("::").next().unwrap_or(rest)).collect();
            if roots.is_empty() {
                continue;
            }
            let items = {
                let loaded = &state.seen;
                read_items(context, file, &roots, alias, &mut |name| loaded.contains(&format!("{alias}::{name}")))?
            };
            for (name, item) in items {
                let full = format!("{alias}::{name}");
                add_item(jit_, &self.runtime, context, &full, item, self.level)?;
                state.seen.insert(full.clone());
                state.names.push(full.clone());
                now.push(full);
            }
        }
        if !now.is_empty() {
            jit_.publish(&self.runtime)?;
        }
        Ok(now)
    }

    /// Reads what `module` (MLIR, before or after the lowering to `llvm`) declares and does not define, if it is an item of an imported file.
    pub fn load_for(&self, context: &Context, jit_: &OrcJit, module: &Module) -> Result<Vec<String>, String> {
        let wanted = declared(module);
        let names: Vec<&str> = wanted.iter().map(String::as_str).collect();
        self.load(context, jit_, &names)
    }

    /// Makes `jit_` load, before it adds a module, the items that module declares ([`Imports::load_for`]). A JIT has one.
    pub fn attach(self: &Arc<Self>, jit_: &OrcJit) {
        let me = self.clone();
        jit_.set_link_hook(Arc::new(move |jit, module| {
            // (the module is alive for the call, and so is its context)
            let context = module.context();
            me.load_for(unsafe { context.to_ref() }, jit, module).map(|_| ())
        }));
    }
}

/// The symbols a module declares at its top level without defining them (a function with no body, a global that is not initialized).
fn declared(module: &Module) -> Vec<String> {
    use melior::ir::RegionLike;
    symbols(module)
        .into_iter()
        .filter(|(_, op)| {
            let defined = op.regions().any(|r| r.first_block().is_some()) || op.attribute("value").is_ok();
            !defined
        })
        .map(|(name, _)| name)
        .collect()
}
