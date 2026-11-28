//! `.dilm` files with MLIR items: what a build that is optimized writes, and what the JIT of a program that imports one reads.
//!
//! The container (index, hashes, references, digest) is `dark_lang_dil::parser::ir::dilm`; this is the codec of the items. An item is the function (and
//! what is nested in it) as an MLIR module, *before* the lowering to the `llvm` dialect, as MLIR's bytecode: the program that imports it has its own
//! pass pipeline, so what is stored is what MLIR can still optimize. The module of an item defines the item and only declares the other functions of
//! the file, so it is read apart from them and the JIT joins them by name.
//!
//! * Writing ([`write`]): the functions of the module are compiled by the MLIR path ([`crate::frontend::compile_library`]), each built alone
//!   ([`crate::build::build_functions`]), and written with `mlirOperationWriteBytecode`. What has no MLIR form stays IR in the same file: what is not a
//!   function, and a generic function (the importer makes its instances; the VM specializes the IR). A generic function MLIR can hold generically
//!   (`kept_for_mlir`) is written as MLIR too, canonicalized once, as the item's `gen` artifact ([`GEN_ARTIFACT`]).
//! * Generic functions ([`link_generics`]): a program that imports with `Bodies::None` gets such a function as a generic declaration; its MLIR module, before
//!   `gen-specialize`, takes the stored body (and the generic functions it calls), so the importer neither reads the IR nor optimizes the body again.
//!   An item that calls a generic function of its file gets it the same way when it is read.
//! * Reading ([`read`]): the items reached from the roots (and what they refer to) are parsed back, and their symbols are renamed to the importer's
//!   (`inc` is `lib::inc` when the file is imported as `lib`, which is the name the program's own `@lib::@inc` has after `flatten-symbols`).
//!   [`add_to_jit`] lowers them and adds them to an [`OrcJit`].
//!
//! * Static data (`llvm.mlir.global`, `memref.global`) is an item too: a small record of its bytes, alignment and constness (not MLIR's bytecode: the data lives
//!   in the shared [`Runtime`], the modules that use it only declare the symbol). Reading registers it once under `alias::name` and publishes it to the JIT.
//! * [`Imports`] holds the files a program imports by alias and loads, on demand and once, exactly the items the program declares and the ones those reach.
//!
//! Bytecode is binary: this does not parse text (see `no_text_is_parsed`, which watches `build.rs`, `jit.rs` and `orc.rs`).

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use dark_lang_adt::map::FastSet as HashSet;
use dark_lang_common::runtime::Runtime;

use dark_lang_dil::parser::ir::{
    attr::AttrValue,
    context::Context as DilContext,
    dilm::{DilmError, DilmFile, GEN_ARTIFACT, Item, Payload},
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
    write_impl(context, ctx, module, &[])
}

/// [`write`], and the machine code of each function for the host this runs on is kept in the file with it, ready to link without compiling
/// ([`write_objects`]; read through [`Imports::add`], which finds it by the key of the importer's host, level and alias). The object names the other items
/// `alias::name`, so there is one object per alias the file may be imported as: `aliases` says which. The file is written twice: the objects are made from
/// the first, and the second holds them.
pub fn write_with_objects(context: &Context, ctx: &Arc<DilContext>, module: &DilModule, aliases: &[&str], level: u8) -> Result<Vec<u8>, DilmError> {
    let first = DilmFile::open(write(context, ctx, module)?)?;
    let mut objects = Vec::new();
    for alias in aliases {
        objects.extend(write_objects(context, &first, alias, level).map_err(DilmError::Unsupported)?);
    }
    write_impl(context, ctx, module, &objects)
}

/// The text of a key, which the container keeps as a string.
fn key_text(key: &[u8]) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
}

fn write_impl(context: &Context, ctx: &Arc<DilContext>, module: &DilModule, objects: &[ObjectArtifact]) -> Result<Vec<u8>, DilmError> {
    let mut compiled_module = module.clone();
    compiled_module.target = dark_lang_features::target::TargetSpec::host(true);
    let compiled = frontend::compile_library(ctx.clone(), compiled_module).map_err(DilmError::Unsupported)?;
    let defined: Vec<String> = {
        let m = &compiled.module;
        m.block_ops(m.module_block())
            .filter(|&op| m.get_string(m.op(op).name) == "func.func" && m.op(op).regions.iter().any(|&r| !m.region(r).blocks.is_empty()))
            .map(|op| m.get_ident(m.op(op).sym_name).to_owned())
            .collect()
    };
    // the static data the module defines, written as the items that define it
    let statics = build::static_data(context, &compiled).map_err(DilmError::Unsupported)?;
    // the generic functions MLIR holds as they are: they are written as MLIR too
    let kept: HashSet<String> = {
        let m = &compiled.module;
        let generics = m.keys.generics;
        let functions: Vec<_> = m
            .block_ops(m.module_block())
            .filter(|&op| {
                m.get_string(m.op(op).name) == "func.func"
                    && matches!(compiled.ctx.get_attr(m.op(op).attrs).as_deref(), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == generics))
            })
            .collect();
        dark_lang_dil::parser::passes::kept_for_mlir(m, &compiled.ctx, &functions)
            .into_iter()
            .map(|op| m.get_ident(m.op(op).sym_name).to_owned())
            .collect()
    };
    dark_lang_dil::parser::ir::dilm::write_with_artifacts(ctx, module, Payload::Mlir, &mut |op| {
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
    }, &mut |item| {
        let mut out: Vec<dark_lang_dil::parser::ir::dilm::Artifact> = objects
            .iter()
            .filter(|o| o.item == item.name)
            .map(|o| dark_lang_dil::parser::ir::dilm::Artifact { kind: "object".to_owned(), key: key_text(&o.key), bytes: o.bytes.clone() })
            .collect();
        // (only generic functions are in `kept`)
        if kept.contains(item.name) {
            out.push(dark_lang_dil::parser::ir::dilm::Artifact {
                kind: GEN_ARTIFACT.to_owned(),
                key: String::new(),
                bytes: generic_bytecode(context, &compiled, item.name).map_err(DilmError::Unsupported)?,
            });
        }
        Ok(out)
    })
}

/// The generic function `name` of `compiled` as MLIR (its parameters `!gen.param<i>`, the other functions declared), canonicalized and with its common
/// subexpressions shared, so an importer specializes a body that is optimized already.
fn generic_bytecode(context: &Context, compiled: &frontend::Compiled, name: &str) -> Result<Vec<u8>, String> {
    let only: HashSet<String> = [name.to_owned()].into_iter().collect();
    let mut built = build::build_functions(context, compiled, None, &only, false)?;
    let manager = melior::pass::PassManager::new(context);
    manager.add_pass(melior::pass::transform::create_canonicalizer());
    manager.add_pass(melior::pass::transform::create_cse());
    manager.run(&mut built).map_err(|e| format!("optimizing the generic function `{name}`: {e}"))?;
    bytecode(&built)
}

/// What an item of an MLIR file holds once it is read.
pub enum Read<'c> {
    /// A function (and what is nested in it), before the lowering to `llvm`, its symbols renamed to `alias::name`.
    Code(Module<'c>),
    /// A global: bytes, alignment and whether it is constant.
    Data(DataItem),
    /// A function as the object file the host's code generator made of it (see [`write_objects`]): the JIT links it, with no pass and no code generation.
    Object(Vec<u8>),
}

/// The bytes of a static datum an item holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataItem {
    pub bytes: Vec<u8>,
    pub align: usize,
    pub constant: bool,
    /// The addresses the data holds: `(offset, symbol, addend)`, the symbol as the exporting module names it.
    pub relocs: Vec<(usize, String, i64)>,
}

fn is_global(op_name: &str) -> bool {
    matches!(op_name, "llvm.mlir.global" | "memref.global")
}

const DATA_MAGIC: &[u8; 4] = b"DLDT";

/// The bytes of a global as an item: magic, flags (1 = constant), alignment and length as u64 little endian, the bytes, then the relocations (a count as u32, and
/// for each the offset and the addend as u64 and i64, and the symbol as a u32 length and its bytes). A record with nothing after the bytes has none.
fn data_record(d: &dark_lang_dil::parser::ir::mlir::MlirData) -> Vec<u8> {
    let mut out = Vec::with_capacity(21 + d.bytes.len());
    out.extend_from_slice(DATA_MAGIC);
    out.push(u8::from(d.constant));
    out.extend_from_slice(&(d.align as u64).to_le_bytes());
    out.extend_from_slice(&(d.bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&d.bytes);
    if !d.relocs.is_empty() {
        out.extend_from_slice(&(d.relocs.len() as u32).to_le_bytes());
        for (offset, symbol, addend) in &d.relocs {
            out.extend_from_slice(&(*offset as u64).to_le_bytes());
            out.extend_from_slice(&addend.to_le_bytes());
            out.extend_from_slice(&(symbol.len() as u32).to_le_bytes());
            out.extend_from_slice(symbol.as_bytes());
        }
    }
    out
}

fn parse_data(bytes: &[u8]) -> Option<DataItem> {
    let rest = bytes.strip_prefix(DATA_MAGIC)?;
    let (&flags, rest) = rest.split_first()?;
    let align = u64::from_le_bytes(rest.get(..8)?.try_into().ok()?) as usize;
    let len = u64::from_le_bytes(rest.get(8..16)?.try_into().ok()?) as usize;
    let body = rest.get(16..16usize.checked_add(len)?)?;
    let mut tail = &rest[16 + len..];
    let mut relocs = Vec::new();
    if !tail.is_empty() {
        let count = u32::from_le_bytes(tail.get(..4)?.try_into().ok()?) as usize;
        tail = &tail[4..];
        for _ in 0..count {
            let offset = u64::from_le_bytes(tail.get(..8)?.try_into().ok()?) as usize;
            let addend = i64::from_le_bytes(tail.get(8..16)?.try_into().ok()?);
            let n = u32::from_le_bytes(tail.get(16..20)?.try_into().ok()?) as usize;
            let symbol = std::str::from_utf8(tail.get(20..20usize.checked_add(n)?)?).ok()?.to_owned();
            tail = &tail[20 + n..];
            relocs.push((offset, symbol, addend));
        }
        if !tail.is_empty() {
            return None;
        }
    }
    Some(DataItem { bytes: body.to_vec(), align, constant: flags & 1 == 1, relocs })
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
    object: &mut dyn FnMut(&Item) -> Option<Vec<u8>>,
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
        // (machine code that was made for this host is linked as it is: the bytecode is not even read)
        if let Some(bytes) = object(item) {
            out.push((name, Read::Object(bytes)));
            continue;
        }
        let mut module = parse_code(context, file, item, &names, alias)?;
        // a generic function of the file it calls: its stored body, so `gen-specialize` makes the instance when the item is lowered
        link_generics(context, &mut module, file, alias)?;
        out.push((name, Read::Code(module)));
    }
    Ok(out)
}

/// Gives each generic function `module` declares as `alias::name`, when `file` holds it as MLIR (its [`GEN_ARTIFACT`]), the body stored there, and adds
/// what that body names and `module` does not have (the generic functions it calls get theirs in turn; the other functions come as declarations, which the
/// JIT supplies). Run it before `gen-specialize` (`jit::lower`). Returns the generic functions linked, `alias::name`.
pub fn link_generics(context: &Context, module: &mut Module, file: &DilmFile, alias: &str) -> Result<Vec<String>, String> {
    use melior::ir::RegionLike;
    let names: HashSet<&str> = file.items().iter().map(|i| i.name.as_str()).collect();
    let prefix = format!("{alias}::");
    let mut linked = Vec::new();
    loop {
        // the generic declarations the file has a body for
        let wanted: Vec<String> = symbols(module)
            .into_iter()
            .filter(|(name, op)| {
                op.attribute("generics").is_ok()
                    && !op.regions().any(|r| r.first_block().is_some())
                    && !linked.contains(name)
                    && name
                        .strip_prefix(&prefix)
                        .and_then(|short| file.item(short))
                        .is_some_and(|item| file.artifact(item, GEN_ARTIFACT, "").is_some())
            })
            .map(|(name, _)| name)
            .collect();
        if wanted.is_empty() {
            return Ok(linked);
        }
        for full in wanted {
            let item = file.item(&full[prefix.len()..]).ok_or("an item that is gone")?;
            let bytes = file.artifact(item, GEN_ARTIFACT, "").ok_or("an artifact that is gone")?;
            // SAFETY: the buffer is alive for the call; the context is the one the module is made in
            let raw = unsafe {
                mlir_sys::mlirModuleCreateParse(context.to_raw(), mlir_sys::MlirStringRef { data: bytes.as_ptr() as *const _, length: bytes.len() })
            };
            if raw.ptr.is_null() {
                return Err(format!("MLIR could not read the generic form of `{}`", item.name));
            }
            // SAFETY: a module MLIR just made, owned here
            let mut stored = unsafe { Module::from_raw(raw) };
            rename(context, &mut stored, &names, alias);
            let present: HashSet<String> = symbols(module).into_iter().map(|(name, _)| name).collect();
            // what the body refers to: the stored module declares every function of the file
            let body = symbols(&stored).into_iter().find(|(n, _)| *n == full).map(|(_, op)| op.to_string()).unwrap_or_default();
            let named = |name: &str| body.contains(&format!("@\"{name}\"")) || body.contains(&format!("@{name}("));
            for (name, op) in symbols(&stored) {
                if name != full && !named(&name) {
                    continue;
                }
                if name == full {
                    // the declaration goes, the definition takes its place
                    if let Some((_, old)) = symbols(module).into_iter().find(|(n, _)| *n == full) {
                        // SAFETY: an operation of `module`, taken out of its block and then destroyed; nothing holds it
                        unsafe {
                            let raw = old.to_raw();
                            mlir_sys::mlirOperationRemoveFromParent(raw);
                            mlir_sys::mlirOperationDestroy(raw);
                        }
                    }
                } else if present.contains(&name) {
                    continue;
                }
                // SAFETY: the copy is owned here until the block takes it; both modules are of `context`
                let copy = unsafe { melior::ir::Operation::from_raw(mlir_sys::mlirOperationClone(op.to_raw())) };
                module.body().append_operation(copy);
            }
            linked.push(full);
        }
    }
}

/// The MLIR module of the function item `item`, its symbols renamed to `alias::name`.
fn parse_code<'c>(context: &'c Context, file: &DilmFile, item: &Item, names: &HashSet<&str>, alias: &str) -> Result<Module<'c>, String> {
    let bytes = file.item_bytes(item);
    // SAFETY: the buffer is alive for the call; the context is the one the module is made in
    let raw = unsafe {
        mlir_sys::mlirModuleCreateParse(context.to_raw(), mlir_sys::MlirStringRef { data: bytes.as_ptr() as *const _, length: bytes.len() })
    };
    if raw.ptr.is_null() {
        return Err(format!("MLIR could not read the bytecode of `{}`", item.name));
    }
    // SAFETY: a module MLIR just made, owned here
    let mut module = unsafe { Module::from_raw(raw) };
    rename(context, &mut module, names, alias);
    Ok(module)
}

/// The functions of `file` reached from `roots`, as [`read_items`] (the globals are not in the result: see [`Imports`] for what registers them).
pub fn read<'c>(context: &'c Context, file: &DilmFile, roots: &[&str], alias: &str) -> Result<Vec<(String, Module<'c>)>, String> {
    Ok(read_items(context, file, roots, alias, &mut |_| false, &mut |_| None)?
        .into_iter()
        .filter_map(|(name, item)| match item {
            Read::Code(m) => Some((name, m)),
            Read::Data(_) | Read::Object(_) => None,
        })
        .collect())
}

/// Gives the functions of `module` that are items of the file (or are inside one: `item::inner`) the name `alias::name`, in the module and in what
/// refers to them.
fn rename(context: &Context, module: &mut Module, items: &HashSet<&str>, alias: &str) {
    let renames: Vec<(String, String)> = symbols(module)
        .into_iter()
        // (a function has entries made for it whose names end in `$…`: `f$boxed`; they belong to the item of `f`)
        .filter(|(name, _)| items.contains(name.split('$').next().unwrap_or(name).split("::").next().unwrap_or(name)))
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
    for (name, item) in read_items(context, file, roots, alias, &mut |_| false, &mut |_| None)? {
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
        Read::Object(bytes) => jit_.add_object(&bytes),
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
    /// The machine code cached for each file (parallel to `files`).
    objects: Vec<Vec<ObjectArtifact>>,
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
        Imports { files: Vec::new(), objects: Vec::new(), runtime, level, state: Mutex::new(Loaded::default()) }
    }

    /// Imports `file` as `alias` (the name its items have in the program: `alias::name`).
    pub fn add(&mut self, alias: &str, file: DilmFile) {
        self.add_with_objects(alias, file, Vec::new());
    }

    /// [`Imports::add`] with the machine code that was cached for the file ([`write_objects`]): an item whose object has the key of this host, this level and
    /// this alias is linked from it instead of compiled.
    pub fn add_with_objects(&mut self, alias: &str, file: DilmFile, objects: Vec<ObjectArtifact>) {
        self.files.push((alias.to_owned(), file));
        self.objects.push(objects);
    }

    /// The cached object of `item` of the file `which` that was made for the host `jit_` runs on, at this level, under this alias. **The one place that
    /// looks an object up**: the file's own artifact store (`DilmFile::artifact(item, "object", key)`) is asked here when the container has it.
    fn object_for(&self, which: usize, item: &Item, jit_: &OrcJit) -> Option<Vec<u8>> {
        let key = object_key(jit_, self.level, &self.files[which].0, item.hash);
        if let Some(o) = self.objects[which].iter().find(|o| o.item == item.name && o.key == key) {
            return Some(o.bytes.clone());
        }
        self.files[which].1.artifact(item, "object", &key_text(&key)).map(<[u8]>::to_vec)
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
        let mut pending: Vec<(String, Vec<(usize, String, i64)>)> = Vec::new();
        for (which, (alias, file)) in self.files.iter().enumerate() {
            let prefix = format!("{alias}::");
            let roots: Vec<&str> =
                names.iter().filter_map(|n| n.strip_prefix(&prefix)).map(|rest| rest.split("::").next().unwrap_or(rest)).collect();
            if roots.is_empty() {
                continue;
            }
            let items = {
                let loaded = &state.seen;
                read_items(
                    context,
                    file,
                    &roots,
                    alias,
                    &mut |name| loaded.contains(&format!("{alias}::{name}")),
                    &mut |item| self.object_for(which, item, jit_),
                )?
            };
            for (name, item) in items {
                let full = format!("{alias}::{name}");
                // (the addresses a datum holds are written once the functions it names are in the JIT: the symbols are the file's, so they take the alias)
                if let Read::Data(d) = &item {
                    if !d.relocs.is_empty() {
                        let names: HashSet<&str> = file.items().iter().map(|i| i.name.as_str()).collect();
                        let relocs = d
                            .relocs
                            .iter()
                            .map(|(offset, symbol, addend)| {
                                let own = names.contains(symbol.split("::").next().unwrap_or(symbol));
                                (*offset, if own { format!("{alias}::{symbol}") } else { symbol.clone() }, *addend)
                            })
                            .collect();
                        pending.push((full.clone(), relocs));
                    }
                }
                add_item(jit_, &self.runtime, context, &full, item, self.level)?;
                state.seen.insert(full.clone());
                state.names.push(full.clone());
                now.push(full);
            }
        }
        if !now.is_empty() {
            jit_.publish(&self.runtime)?;
        }
        for (full, relocs) in pending {
            jit_.write_relocations(&self.runtime, &full, &relocs)?;
        }
        Ok(now)
    }

    /// Gives the generic functions `module` declares from the imported files their stored bodies ([`link_generics`]), before `jit::lower`. Returns the
    /// ones linked.
    pub fn link_generics(&self, context: &Context, module: &mut Module) -> Result<Vec<String>, String> {
        let mut out = Vec::new();
        for (alias, file) in &self.files {
            out.extend(link_generics(context, module, file, alias)?);
        }
        Ok(out)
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

// MARK: machine code in the file

/// The machine code of one item: what a build that is told to cache it stores with the item. `key` says which host, level and alias it was made for (see
/// [`object_key`]); a reader uses `bytes` only when the key is the one of its own JIT.
///
/// The container's artifacts (`write_with_artifacts`, `DilmFile::artifact(item, kind, key)`) take exactly `(key, bytes)` per item: [`write_objects`] makes them
/// and [`Imports::object_for`] is the single place that looks one up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectArtifact {
    pub item: String,
    pub key: Vec<u8>,
    pub bytes: Vec<u8>,
}

/// The key of the object of an item with content hash `hash` that is made for `jit_`'s host at `level` and imported as `alias` (the object names the
/// symbols of the other items `alias::name`, so another alias is another object): the target triple, the CPU and its features, the level, the alias and the
/// hash.
pub fn object_key(jit_: &OrcJit, level: u8, alias: &str, hash: u128) -> Vec<u8> {
    let mut key = jit_.host_key(level);
    key.extend_from_slice(format!("|{alias}|{hash:032x}").as_bytes());
    key
}

/// Makes the object file of every function item of `file` for the host this runs on: each item is read as an importer named `alias` reads it, lowered to the
/// `llvm` dialect, optimized with LLVM's `default<O{level}>` pipeline and compiled to machine code in memory. Globals and IR items have none.
pub fn write_objects(context: &Context, file: &DilmFile, alias: &str, level: u8) -> Result<Vec<ObjectArtifact>, String> {
    let host = OrcJit::new()?;
    let names: HashSet<&str> = file.items().iter().map(|i| i.name.as_str()).collect();
    let mut out = Vec::new();
    for item in file.items() {
        if item.payload != Payload::Mlir || file.item_bytes(item).starts_with(DATA_MAGIC) {
            continue;
        }
        let mut module = parse_code(context, file, item, &names, alias)?;
        jit::lower(context, &mut module)?;
        let bytes = host.emit_object(&module, level)?;
        out.push(ObjectArtifact { item: item.name.clone(), key: object_key(&host, level, alias, item.hash), bytes });
    }
    Ok(out)
}
