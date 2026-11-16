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
//! Bytecode is binary: this does not parse text (see `no_text_is_parsed`, which watches `build.rs`, `jit.rs` and `orc.rs`).

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::Arc;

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
    dark_lang_dil::parser::ir::dilm::write_with(ctx, module, Payload::Mlir, &mut |op| {
        let data = module.op(op);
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

/// The items of `file` that are reached from `roots`, as MLIR modules with their symbols renamed to `alias::name`, before the lowering to `llvm`.
/// The names of the items are returned with their modules, in the order they were reached. An item that holds IR (a generic function) is not
/// here: the importing program links it as IR (`Module::link_dilm`).
pub fn read<'c>(context: &'c Context, file: &DilmFile, roots: &[&str], alias: &str) -> Result<Vec<(String, Module<'c>)>, String> {
    let names: HashSet<&str> = file.items().iter().map(|i| i.name.as_str()).collect();
    let mut want: std::collections::VecDeque<String> = roots.iter().map(|r| (*r).to_owned()).collect();
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    while let Some(name) = want.pop_front() {
        if !seen.insert(name.clone()) {
            continue;
        }
        let Some(item) = file.item(&name) else { continue };
        want.extend(item.deps.iter().cloned());
        if item.payload != Payload::Mlir {
            continue;
        }
        let bytes = file.item_bytes(item);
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
        out.push((name, module));
    }
    Ok(out)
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

/// Reads the items reached from `roots` ([`read`]), lowers each to the `llvm` dialect and adds it to `jit` (optimized with `level`). Returns the names of
/// the items that were added.
pub fn add_to_jit(jit_: &OrcJit, context: &Context, file: &DilmFile, roots: &[&str], alias: &str, level: u8) -> Result<Vec<String>, String> {
    let mut added = Vec::new();
    for (name, mut module) in read(context, file, roots, alias)? {
        jit::lower(context, &mut module)?;
        jit_.add_module(&module, level)?;
        added.push(name);
    }
    Ok(added)
}
