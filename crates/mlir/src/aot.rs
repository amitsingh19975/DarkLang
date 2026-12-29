//! Ahead-of-time (AOT) native compilation: DIL → MLIR → LLVM IR → optimized `.o` / `.s` / `.ll` → native executable.

use std::ffi::{CStr, CString, c_char};
use std::path::{Path, PathBuf};
use std::process::Command;

use dark_lang_common::index::Index;

use llvm_sys::core::{
    LLVMAddGlobal, LLVMArrayType2, LLVMConstInt, LLVMConstStringInContext2, LLVMConstStructInContext,
    LLVMContextDispose, LLVMDeleteGlobal, LLVMDisposeMemoryBuffer, LLVMDisposeMessage,
    LLVMDisposeModule, LLVMGetBufferSize, LLVMGetBufferStart, LLVMGetFirstUse, LLVMGetNamedFunction,
    LLVMGetNamedGlobal, LLVMGetNextUse, LLVMGetUser, LLVMInstructionEraseFromParent,
    LLVMInt8TypeInContext, LLVMInt64TypeInContext, LLVMIsACallInst, LLVMPointerTypeInContext,
    LLVMPrintModuleToString, LLVMReplaceAllUsesWith, LLVMSetAlignment, LLVMSetDataLayout,
    LLVMSetGlobalConstant, LLVMSetInitializer, LLVMSetLinkage, LLVMSetTarget, LLVMSetValueName2,
};
use llvm_sys::LLVMLinkage;
use llvm_sys::prelude::{LLVMMemoryBufferRef, LLVMModuleRef, LLVMContextRef, LLVMValueRef};
use llvm_sys::target::{
    LLVM_InitializeAllAsmPrinters, LLVM_InitializeAllTargetInfos, LLVM_InitializeAllTargetMCs,
    LLVM_InitializeAllTargets, LLVM_InitializeNativeAsmPrinter, LLVM_InitializeNativeTarget,
    LLVMCopyStringRepOfTargetData, LLVMDisposeTargetData,
};
use llvm_sys::target_machine::{
    LLVMCodeGenFileType, LLVMCodeGenOptLevel, LLVMCodeModel, LLVMCreateTargetDataLayout,
    LLVMCreateTargetMachine, LLVMDisposeTargetMachine, LLVMGetDefaultTargetTriple,
    LLVMGetHostCPUFeatures, LLVMGetHostCPUName, LLVMGetTargetFromTriple, LLVMRelocMode,
    LLVMTargetMachineEmitToMemoryBuffer,
};
use llvm_sys::transforms::pass_builder::{
    LLVMCreatePassBuilderOptions, LLVMDisposePassBuilderOptions, LLVMRunPasses,
};

use crate::frontend::Program;
use crate::orc::{
    LtoMode, TARGET_REGISTRATION, keep_frame_pointers, llvm_pass_pipeline_with_lto, mark_streaming,
    message, translate,
};

/// Return kind of the Dark entry function when synthesizing a C `main` wrapper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryReturn {
    Void,
    I32,
    I64,
    /// `fn(argc: i32, argv: u64) -> i32`: the C `main`'s own arguments are handed on (`std.start` entry).
    Start,
}

/// Configuration for ahead-of-time compilation.
#[derive(Clone, Debug)]
pub struct AotOptions {
    /// LLVM optimization level (`0..=3`).
    pub opt_level: u8,
    /// LTO pipeline mode (`None`, `Thin`, `Full`).
    pub lto: LtoMode,
    /// Optional target spec override for cross-compilation (defaults to host native target).
    pub target: Option<dark_lang_features::target::TargetSpec>,
    /// Optional target CPU override (defaults to `target.cpu`, host native CPU, or `"generic"` when cross-compiling).
    pub cpu: Option<String>,
    /// Optional target feature string override (defaults to host native features).
    pub features: Option<String>,
    /// Write optimized LLVM IR text to this path.
    pub emit_llvm: Option<PathBuf>,
    /// Write target assembly text to this path.
    pub emit_asm: Option<PathBuf>,
    /// Write the compiled native object file (`.o`) to this path.
    pub emit_obj: Option<PathBuf>,
    /// Link a standalone native executable at this path.
    pub output: Option<PathBuf>,
    /// Link a shared library (`.dylib` / `.so`) exposing `@export` symbols at this path.
    pub emit_dylib: Option<PathBuf>,
    /// Lowered entry symbol name (e.g. `"main"` or `"main$0"`) for linking an executable.
    pub entry_symbol: Option<String>,
    /// Return convention of [`Self::entry_symbol`].
    pub entry_return: EntryReturn,
    /// Additional libraries to link (`-l<name>`).
    pub link_libs: Vec<String>,
    /// Raw linker arguments passed to `cc` (`-L...`, `-Wl,...`, extra `.o`/`.c` files, etc.).
    pub link_args: Vec<String>,
    /// Raw LLVM command line options (`-opt-bisect-limit=100`, `-print-after-all`). LLVM keeps them for the whole process.
    pub llvm_args: Vec<String>,
    /// Extra LLVM bitcode (`.bc`) files to merge before LLVM optimization for cross-language inlining.
    pub bitcode_files: Vec<String>,
    /// Optional content-addressed object file cache path (`.o`). When present and readable (and
    /// neither `.ll` nor `.s` is requested), MLIR/LLVM lowering is skipped and the cached object
    /// bytes are linked directly; on a miss, the freshly compiled object bytes are saved here.
    pub cached_object: Option<PathBuf>,
    /// Optional list of `std` symbol names for 2-CGU debug incremental caching (`cgu_std.o` + `cgu_app.o`).
    pub cgu_std_symbols: Vec<String>,
    /// Directory for cached CGU object files (e.g. `build/.cache/obj`).
    pub cgu_cache_dir: Option<PathBuf>,
}

impl AotOptions {
    /// Whether the program's functions may be compiled in units, each with an object of its own. They then are unless
    /// it has too few to be worth it, and `cached_object`, the object of the whole program, is neither read nor written.
    pub fn may_compile_in_units(&self) -> bool {
        self.opt_level == 0
            && self.emit_llvm.is_none()
            && self.emit_asm.is_none()
            && self.emit_obj.is_none()
            && self.output.is_some()
            && self.emit_dylib.is_none()
            && self.cgu_cache_dir.is_some()
            && !self.cgu_std_symbols.is_empty()
    }
}

impl Default for AotOptions {
    fn default() -> Self {
        Self {
            opt_level: 2,
            lto: LtoMode::None,
            target: None,
            cpu: None,
            features: None,
            emit_llvm: None,
            emit_asm: None,
            emit_obj: None,
            output: None,
            emit_dylib: None,
            entry_symbol: None,
            entry_return: EntryReturn::I64,
            link_libs: Vec::new(),
            link_args: Vec::new(),
            llvm_args: Vec::new(),
            bitcode_files: Vec::new(),
            cached_object: None,
            cgu_std_symbols: Vec::new(),
            cgu_cache_dir: None,
        }
    }
}

/// Scans `compiled` for external `func.func` declarations with `lib = "..."`, separating
/// LLVM bitcode (`.bc`) modules (to merge before optimization) from native link libraries.
fn collect_external_libs(compiled: &crate::frontend::Compiled) -> (Vec<String>, Vec<String>) {
    use dark_lang_dil::parser::ir::attr::AttrValue;
    let mut bc_files = Vec::new();
    let mut native_libs = Vec::new();
    let mut seen_bc = std::collections::HashSet::new();
    let mut seen_lib = std::collections::HashSet::new();
    let m = &compiled.module;
    let ctx = &compiled.ctx;
    for op_id in m.block_ops(m.module_block()) {
        let op = m.op(op_id);
        if m.get_string(op.name) != "func.func" {
            continue;
        }
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) else {
            continue;
        };
        let lib_str = items.iter().find_map(|(k, v)| {
            if m.get_string(*k) == "lib"
                && let Some(AttrValue::Str(s, _)) = ctx.get_attr(*v)
            {
                Some(m.get_string(*s).to_owned())
            } else {
                None
            }
        });
        let Some(lib) = lib_str else {
            continue;
        };
        if lib.ends_with(".bc") {
            if seen_bc.insert(lib.clone()) {
                let sidecar = format!("{lib}.libs");
                if let Ok(contents) = std::fs::read_to_string(&sidecar) {
                    for line in contents.lines().map(str::trim).filter(|l| !l.is_empty()) {
                        if seen_lib.insert(line.to_owned()) {
                            native_libs.push(line.to_owned());
                        }
                    }
                }
                bc_files.push(lib);
            }
        } else if lib != "process" && lib != "c" && seen_lib.insert(lib.clone()) {
            native_libs.push(lib);
        }
    }
    (bc_files, native_libs)
}

/// Artifacts produced by [`compile_aot`].
pub struct AotArtifacts {
    pub object_bytes: Vec<u8>,
    pub llvm_ir: Option<String>,
    pub asm: Option<String>,
}

/// Erases `llvm.objc.clang.arc.noop.use(...)` and `llvm.objc.clang.arc.use(...)` intrinsic calls
/// at `-O0` where LLVM's `ObjCARCContract` pass does not run, preventing SelectionDAG aborts.
unsafe fn strip_objc_arc_noop_uses(module: LLVMModuleRef) {
    unsafe {
        for name in [c"llvm.objc.clang.arc.noop.use", c"llvm.objc.clang.arc.use"] {
            let func = LLVMGetNamedFunction(module, name.as_ptr());
            if func.is_null() {
                continue;
            }
            let mut u = LLVMGetFirstUse(func);
            let mut to_erase = Vec::new();
            while !u.is_null() {
                let user = LLVMGetUser(u);
                u = LLVMGetNextUse(u);
                if !user.is_null() && !LLVMIsACallInst(user).is_null() {
                    to_erase.push(user);
                }
            }
            for inst in to_erase {
                LLVMInstructionEraseFromParent(inst);
            }
        }
    }
}

struct StreamingFnv1a(u64);

impl StreamingFnv1a {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x1000_0000_01b3);
        }
    }
}

impl std::fmt::Write for StreamingFnv1a {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.update(s.as_bytes());
        Ok(())
    }
}

/// Hashes `dil_text` while canonicalizing what differs between parallel scheduler runs without changing the code:
/// `%value` names (taken in first-seen order) and the number of a `source(N, ..)` location (taken as its file's name).
fn hash_canonical_dil(h: &mut StreamingFnv1a, dil_text: &str, source_name: &mut dyn FnMut(u32) -> Option<String>) {
    let mut numbers: dark_lang_adt::map::FastMap<&str, u32> = Default::default();
    let bytes = dil_text.as_bytes();
    let (mut from, mut i, mut quoted) = (0usize, 0usize, false);
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if quoted => i += 1,
            b'"' => quoted = !quoted,
            b'%' if !quoted => {
                let end = (i + 1..bytes.len())
                    .find(|&k| !(bytes[k].is_ascii_alphanumeric() || bytes[k] == b'_'))
                    .unwrap_or(bytes.len());
                let next = numbers.len() as u32;
                let number = *numbers.entry(&dil_text[i + 1..end]).or_insert(next);
                h.update(&bytes[from..=i]);
                h.update(&number.to_le_bytes());
                (from, i) = (end, end);
                continue;
            }
            b's' if !quoted && bytes[i..].starts_with(b"source(") => {
                let start = i + "source(".len();
                let end = (start..bytes.len()).find(|&k| !bytes[k].is_ascii_digit()).unwrap_or(bytes.len());
                if let Some(name) = dil_text[start..end].parse().ok().and_then(&mut *source_name) {
                    h.update(&bytes[from..start]);
                    h.update(name.as_bytes());
                    (from, i) = (end, end);
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    h.update(&bytes[from..]);
}

fn hash_cgu_ops(
    compiled: &crate::frontend::Compiled,
    ops: &[(String, dark_lang_dil::parser::ir::ids::OpId)],
    opts: &AotOptions,
) -> u64 {
    use dark_lang_dil::parser::ir::dumper::{DumpOptions, Writer};
    let mut h = StreamingFnv1a::new();
    hash_codegen(&mut h, opts);
    let mut op_buf = String::with_capacity(4096);
    let sources = compiled.ctx.extension::<dark_lang_dil::parser::ir::source::SourceRegistry>();
    let mut names: dark_lang_adt::map::FastMap<u32, Option<String>> = Default::default();
    let mut source_name = |id: u32| names.entry(id).or_insert_with(|| sources.get(id).map(|s| s.name())).clone();
    for (_, op_id) in ops {
        op_buf.clear();
        let _ = Writer::with_options(&mut op_buf, DumpOptions::default())
            .write_op(&compiled.ctx, &compiled.module, *op_id);
        hash_canonical_dil(&mut h, &op_buf, &mut source_name);
    }
    h.0
}

/// What every cached object depends on beside its own contents: how it is generated, and by which compiler.
fn hash_codegen(h: &mut StreamingFnv1a, opts: &AotOptions) {
    h.update(b"dark-cgu-v3");
    h.update(&[opts.opt_level]);
    if let Some(t) = &opts.target {
        h.update(t.triple.llvm_string().as_bytes());
    }
    for arg in opts.llvm_args.iter().chain(&opts.cpu).chain(&opts.features) {
        h.update(arg.as_bytes());
        h.update(&[0]);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Ok(meta) = std::fs::metadata(&exe)
    {
        h.update(&meta.len().to_le_bytes());
        if let Ok(mt) = meta.modified()
            && let Ok(d) = mt.duration_since(std::time::UNIX_EPOCH)
        {
            h.update(&d.as_nanos().to_le_bytes());
        }
    }
}

/// What the object of the linked bitcode is made from: the bitcode itself, and the functions the program declares
/// without a body, since a bitcode file is linked in only when one of them is in it.
fn hash_bitcode(compiled: &crate::frontend::Compiled, opts: &AotOptions) -> Result<u64, String> {
    let mut h = StreamingFnv1a::new();
    hash_codegen(&mut h, opts);
    for path in &opts.bitcode_files {
        let bytes = std::fs::read(path).map_err(|e| format!("failed to read LLVM bitcode `{path}`: {e}"))?;
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    }
    let m = &compiled.module;
    let mut declared: Vec<&str> = m
        .block_ops(m.module_block())
        .map(|op| m.op(op))
        .filter(|op| op.sym_name.is_valid() && op.regions.iter().all(|&r| m.region(r).blocks.is_empty()))
        .map(|op| m.get_ident(op.sym_name))
        .collect();
    declared.sort_unstable();
    for name in declared {
        h.update(name.as_bytes());
        h.update(&[0]);
    }
    Ok(h.0)
}

/// How many units the program's own functions are compiled in.
const APP_CGUS: usize = 16;

/// How many units those of the standard library are. Fewer than the program's: each unit costs about the same before its
/// first function, and as one they were the unit everything else waited for.
const STD_CGUS: usize = 8;

/// Object files of units kept beside those the last build used.
const KEPT_UNITS: usize = 256;

/// Which of `units` a function is compiled in: by its name alone, so that it does not move when others come or go.
fn unit_of(name: &str, units: usize) -> usize {
    let mut h = StreamingFnv1a::new();
    h.update(name.as_bytes());
    (h.0 % units as u64) as usize
}

/// Adds to `unit` the generic functions its functions call, and those they call. A generic function has no code of its
/// own: an instance is made where it is called, from a body that has to be there. (Objects that make the same instance
/// have it merged by the linker.) Being in the unit, a body is also part of what the unit's object is cached by.
fn add_generics(
    compiled: &crate::frontend::Compiled,
    generics: &dark_lang_adt::map::FastMap<dark_lang_common::value_store::IdentifierId, dark_lang_dil::parser::ir::ids::OpId>,
    unit: &mut Vec<(String, dark_lang_dil::parser::ir::ids::OpId)>,
) {
    use dark_lang_dil::parser::ir::{attr::AttrValue, mlir::{MlirAttr, ir_attr}};
    let m = &compiled.module;
    let mut added = dark_lang_adt::map::FastSet::default();
    let mut at = 0;
    while let Some(&(_, function)) = unit.get(at) {
        at += 1;
        for op in dark_lang_dil::parser::ir::walk::ops_under(m, function) {
            if let Some(MlirAttr::Ir(AttrValue::SymbolRef(path, _))) = ir_attr(&compiled.ctx, m, op, "callee")
                && let Some(&name) = path.last()
                && let Some(&generic) = generics.get(&name)
                && added.insert(name)
            {
                unit.push((m.get_ident(name).to_owned(), generic));
            }
        }
    }
}

/// One object file to make: the functions that go in it, and whether the linked bitcode does.
struct Unit {
    functions: dark_lang_adt::map::FastSet<String>,
    path: PathBuf,
    bitcode: bool,
}

/// `work` done on each of `items` on as many threads as there are cores, and the results in the order of the items.
fn on_threads<T: Sync, R: Send + Sync>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Result<Vec<R>, String> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done: Vec<std::sync::OnceLock<R>> = items.iter().map(|_| std::sync::OnceLock::new()).collect();
    let take = || loop {
        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let Some(item) = items.get(i) else { break };
        let _ = done[i].set(work(item));
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(items.len());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            std::thread::Builder::new()
                .name("dark-codegen".to_owned())
                .stack_size(64 << 20)
                .spawn_scoped(scope, take)
                .map_err(|e| format!("can't start a code generation thread: {e}"))?;
        }
        Ok::<(), String>(())
    })?;
    Ok(done.into_iter().filter_map(std::sync::OnceLock::into_inner).collect())
}

fn compile_units(compiled: &crate::frontend::Compiled, units: &[Unit], opts: &AotOptions) -> Result<(), String> {
    let mut without = opts.clone();
    without.bitcode_files.clear();
    on_threads(units, |unit| compile_unit(compiled, unit, if unit.bitcode { opts } else { &without }))?.into_iter().collect()
}

fn compile_unit(compiled: &crate::frontend::Compiled, unit: &Unit, opts: &AotOptions) -> Result<(), String> {
    let context = crate::jit::context();
    let mut module = crate::build::build_functions(&context, compiled, None, &unit.functions, false)?;
    crate::jit::lower_with(&context, &mut module, false)?;
    let artifacts = emit_native_from_llvm_dialect_ex(&module, &[], opts, false, false)?;
    write_object(&unit.path, &artifacts.object_bytes)
}

/// Written beside and renamed: a build that is stopped leaves no half object under a name that is trusted.
fn write_object(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension(format!("o.tmp.{}", std::process::id()));
    std::fs::write(&tmp, bytes)
        .and_then(|()| std::fs::rename(&tmp, path))
        .map_err(|e| format!("can't write {}: {e}", path.display()))
}

/// Removes the oldest unit objects past [`KEPT_UNITS`], never one in `used`.
fn prune_units(dir: &Path, used: &[PathBuf]) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut old: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| !used.contains(p) && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("cgu_")))
        .filter_map(|p| Some((std::fs::metadata(&p).and_then(|m| m.modified()).ok()?, p)))
        .collect();
    old.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, path) in old.into_iter().skip(KEPT_UNITS) {
        let _ = std::fs::remove_file(path);
    }
}

unsafe extern "C" {
    fn dark_llvm_parse_options(argc: std::ffi::c_int, argv: *const *const c_char, error: *mut c_char, size: usize) -> bool;
}

/// Hands `args` to LLVM's option parser. Its options are process-wide and most may be set only once, so a later build of
/// the same process has to ask for the same ones.
fn set_llvm_args(args: &[String]) -> Result<(), String> {
    static APPLIED: std::sync::OnceLock<(Vec<String>, Option<String>)> = std::sync::OnceLock::new();
    if args.is_empty() {
        return Ok(());
    }
    let (applied, rejected) = APPLIED.get_or_init(|| {
        let owned: Vec<std::ffi::CString> = std::iter::once("dark")
            .chain(args.iter().map(String::as_str))
            .filter_map(|a| std::ffi::CString::new(a).ok())
            .collect();
        let argv: Vec<*const c_char> = owned.iter().map(|a| a.as_ptr()).collect();
        let mut error = [0 as c_char; 512];
        let ok = unsafe { dark_llvm_parse_options(argv.len() as _, argv.as_ptr(), error.as_mut_ptr(), error.len()) };
        let message = (!ok).then(|| unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }.to_string_lossy().trim().to_owned());
        (args.to_vec(), message)
    });
    match rejected {
        _ if applied != args => Err(format!("LLVM options are process-wide: {applied:?} are set, so {args:?} cannot be")),
        Some(message) => Err(message.clone()),
        None => Ok(()),
    }
}

/// Compiles `program` ahead of time through DIL → MLIR → LLVM IR → native object code,
/// writing any requested `.ll` / `.s` / `.o` / linked executable outputs.
pub fn compile_aot(program: &Program, opts: &AotOptions) -> Result<AotArtifacts, String> {
    set_llvm_args(&opts.llvm_args)?;
    let mut effective_opts = opts.clone();

    // Fast path: when a content-addressed `.o` cache entry and its `.libs` sidecar both exist
    // (and neither `.ll` nor `.s` is requested), skip the entire DIL + MLIR + LLVM pipeline!
    let cached_hit = if opts.emit_llvm.is_none()
        && opts.emit_asm.is_none()
        && let Some(cache_path) = &opts.cached_object
        && let Ok(object_bytes) = std::fs::read(cache_path)
        && let Ok(libs_text) = std::fs::read_to_string(cache_path.with_extension("o.libs"))
    {
        for line in libs_text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            if !effective_opts.link_libs.iter().any(|l| l == line) {
                effective_opts.link_libs.push(line.to_owned());
            }
        }
        Some(AotArtifacts {
            object_bytes,
            llvm_ir: None,
            asm: None,
        })
    } else {
        None
    };

    let timing = std::env::var_os("DARK_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let artifacts = if let Some(hit) = cached_hit {
        if timing {
            eprintln!("[timing] aot: cached_object hit={:.1}ms", t0.elapsed().as_secs_f64() * 1000.0);
        }
        hit
    } else {
        let t_dil = std::time::Instant::now();
        let compiled = program.compile_for_target(opts.target.as_ref(), false)?;
        let dil_ms = t_dil.elapsed().as_secs_f64() * 1000.0;
        let (mut auto_bc, auto_libs) = collect_external_libs(&compiled);
        for bc in &opts.bitcode_files {
            if !auto_bc.contains(bc) {
                auto_bc.push(bc.clone());
            }
        }
        effective_opts.bitcode_files = auto_bc;
        for lib in &auto_libs {
            if !effective_opts.link_libs.contains(lib) {
                effective_opts.link_libs.push(lib.clone());
            }
        }

        // Debug incremental path: the program's functions are split into units that are compiled in parallel and cached
        // by what is in them, `STD_CGUS` for `std` and `APP_CGUS` for the rest, so that an edit compiles again only the units
        // it changed. The primary object has the data, and no function; the linked bitcode has an object to itself.
        if effective_opts.may_compile_in_units() {
            let std_allow: dark_lang_adt::map::FastSet<&str> =
                effective_opts.cgu_std_symbols.iter().map(String::as_str).collect();
            let mut std_count = 0usize;
            let mut app_count = 0usize;
            let mut units: Vec<Vec<(String, dark_lang_dil::parser::ir::ids::OpId)>> = vec![Vec::new(); STD_CGUS + APP_CGUS];
            let m = &compiled.module;
            let mut generics: dark_lang_adt::map::FastMap<dark_lang_common::value_store::IdentifierId, dark_lang_dil::parser::ir::ids::OpId> =
                Default::default();
            for op_id in m.block_ops(m.module_block()) {
                let op = m.op(op_id);
                if !op.sym_name.is_valid()
                    || !op.regions.iter().any(|&r| !m.region(r).blocks.is_empty())
                {
                    continue;
                }
                if dark_lang_dil::parser::ir::mlir::ir_attr(&compiled.ctx, m, op_id, "generics").is_some() {
                    generics.insert(op.sym_name, op_id);
                    continue;
                }
                let sym = m.get_ident(op.sym_name).to_owned();
                if std_allow.contains(sym.as_str()) {
                    std_count += 1;
                    units[unit_of(&sym, STD_CGUS)].push((sym, op_id));
                } else {
                    app_count += 1;
                    units[STD_CGUS + unit_of(&sym, APP_CGUS)].push((sym, op_id));
                }
            }
            if !generics.is_empty() {
                for unit in &mut units {
                    add_generics(&compiled, &generics, unit);
                }
            }
            if std_count >= 32 && app_count > 0 {
                let cache_dir = effective_opts.cgu_cache_dir.as_ref().unwrap();
                let _ = std::fs::create_dir_all(cache_dir);
                let t_hash = std::time::Instant::now();
                let mut filled = Vec::new();
                for (i, unit) in units.iter_mut().enumerate() {
                    if !unit.is_empty() {
                        unit.sort_by(|a, b| a.0.cmp(&b.0));
                        filled.push((if i < STD_CGUS { "std" } else { "app" }, &*unit));
                    }
                }
                let hashes = on_threads(&filled, |(_, unit)| hash_cgu_ops(&compiled, unit, &effective_opts))?;
                let mut objects = Vec::new();
                let mut stale = Vec::new();
                // the C and C++ bitcode in an object of its own: it is by far the slowest to generate, and seldom changes.
                // First in the list, so that a thread takes it at once.
                if !effective_opts.bitcode_files.is_empty() {
                    let hash = hash_bitcode(&compiled, &effective_opts)?;
                    let path = cache_dir.join(format!("cgu_bc_{hash:016x}.o"));
                    if !path.is_file() {
                        stale.push(Unit { functions: Default::default(), path: path.clone(), bitcode: true });
                    }
                    objects.push(path);
                }
                for ((kind, unit), hash) in filled.iter().zip(hashes) {
                    let path = cache_dir.join(format!("cgu_{kind}_{hash:016x}.o"));
                    if !path.is_file() {
                        let functions = unit.iter().map(|(n, _)| n.clone()).collect();
                        stale.push(Unit { functions, path: path.clone(), bitcode: false });
                    }
                    objects.push(path);
                }
                let hash_ms = t_hash.elapsed().as_secs_f64() * 1000.0;

                // the data and the bitcode need none of the units, so they are made meanwhile
                let (units_ms, data_art, t_data) = std::thread::scope(|scope| {
                    let in_units = scope.spawn(|| {
                        let t_units = std::time::Instant::now();
                        compile_units(&compiled, &stale, &effective_opts).map(|()| t_units.elapsed().as_secs_f64() * 1000.0)
                    });
                    let t_data = std::time::Instant::now();
                    let mlir_ctx = crate::jit::context();
                    let mut data_mlir = crate::build::build_functions(&mlir_ctx, &compiled, None, &Default::default(), false)?;
                    let globals = crate::build::static_data(&mlir_ctx, &compiled)?;
                    crate::jit::lower_with(&mlir_ctx, &mut data_mlir, false)?;
                    let mut data_opts = effective_opts.clone();
                    data_opts.bitcode_files.clear();
                    let data_art = emit_native_from_llvm_dialect_ex(&data_mlir, &globals, &data_opts, true, false)?;
                    let units_ms = in_units.join().unwrap_or_else(|e| std::panic::resume_unwind(e))?;
                    Ok::<_, String>((units_ms, data_art, t_data))
                })?;
                if timing {
                    eprintln!(
                        "[timing] aot(cgu): dil_passes={dil_ms:.1}ms hash={hash_ms:.1}ms units({} of {} compiled)={units_ms:.1}ms data={:.1}ms",
                        stale.iter().filter(|u| !u.bitcode).count(),
                        filled.len(),
                        t_data.elapsed().as_secs_f64() * 1000.0
                    );
                }

                prune_units(cache_dir, &objects);
                for path in &objects {
                    effective_opts.link_args.push(path.to_string_lossy().into_owned());
                }
                data_art
            } else {
                let t_mlir_build = std::time::Instant::now();
                let mlir_ctx = crate::jit::context();
                let mut mlir_mod = crate::build::build(&mlir_ctx, &compiled)?;
                let globals = crate::build::static_data(&mlir_ctx, &compiled)?;
                let mlir_build_ms = t_mlir_build.elapsed().as_secs_f64() * 1000.0;

                let t_mlir_lower = std::time::Instant::now();
                crate::jit::lower_with(&mlir_ctx, &mut mlir_mod, effective_opts.opt_level > 0)?;
                let mlir_lower_ms = t_mlir_lower.elapsed().as_secs_f64() * 1000.0;

                let t_llvm = std::time::Instant::now();
                let artifacts = emit_native_from_llvm_dialect(&mlir_mod, &globals, &effective_opts)?;
                let llvm_ms = t_llvm.elapsed().as_secs_f64() * 1000.0;
                if timing {
                    eprintln!(
                        "[timing] aot: dil_passes={dil_ms:.1}ms mlir_build={mlir_build_ms:.1}ms mlir_lower={mlir_lower_ms:.1}ms llvm_emit={llvm_ms:.1}ms (opt={})",
                        effective_opts.opt_level
                    );
                }
                if let Some(cache_path) = &opts.cached_object {
                    if let Some(parent) = cache_path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let _ = std::fs::write(cache_path, &artifacts.object_bytes);
                    let _ = std::fs::write(cache_path.with_extension("o.libs"), auto_libs.join("\n"));
                }
                artifacts
            }
        } else {
            let t_mlir_build = std::time::Instant::now();
            let mlir_ctx = crate::jit::context();
            let mut mlir_mod = crate::build::build(&mlir_ctx, &compiled)?;
            let globals = crate::build::static_data(&mlir_ctx, &compiled)?;
            let mlir_build_ms = t_mlir_build.elapsed().as_secs_f64() * 1000.0;

            let t_mlir_lower = std::time::Instant::now();
            crate::jit::lower_with(&mlir_ctx, &mut mlir_mod, effective_opts.opt_level > 0)?;
            let mlir_lower_ms = t_mlir_lower.elapsed().as_secs_f64() * 1000.0;

            let t_llvm = std::time::Instant::now();
            let artifacts = emit_native_from_llvm_dialect(&mlir_mod, &globals, &effective_opts)?;
            let llvm_ms = t_llvm.elapsed().as_secs_f64() * 1000.0;
            if timing {
                eprintln!(
                    "[timing] aot: dil_passes={dil_ms:.1}ms mlir_build={mlir_build_ms:.1}ms mlir_lower={mlir_lower_ms:.1}ms llvm_emit={llvm_ms:.1}ms (opt={})",
                    effective_opts.opt_level
                );
            }
            if let Some(cache_path) = &opts.cached_object {
                if let Some(parent) = cache_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(cache_path, &artifacts.object_bytes);
                let _ = std::fs::write(cache_path.with_extension("o.libs"), auto_libs.join("\n"));
            }
            artifacts
        }
    };

    if let Some(ll_path) = &opts.emit_llvm
        && let Some(ir) = &artifacts.llvm_ir
    {
        std::fs::write(ll_path, ir)
            .map_err(|e| format!("failed to write LLVM IR to {}: {e}", ll_path.display()))?;
    }
    if let Some(asm_path) = &opts.emit_asm
        && let Some(asm) = &artifacts.asm
    {
        std::fs::write(asm_path, asm)
            .map_err(|e| format!("failed to write assembly to {}: {e}", asm_path.display()))?;
    }
    if let Some(obj_path) = &opts.emit_obj {
        std::fs::write(obj_path, &artifacts.object_bytes)
            .map_err(|e| format!("failed to write object file to {}: {e}", obj_path.display()))?;
    }
    if let Some(out_exe) = &effective_opts.output {
        let t_link = std::time::Instant::now();
        link_executable(&artifacts.object_bytes, out_exe, &effective_opts)?;
        if timing {
            eprintln!("[timing] aot: link={:.1}ms", t_link.elapsed().as_secs_f64() * 1000.0);
        }
    }
    if let Some(out_dylib) = &effective_opts.emit_dylib {
        link_shared_library(&artifacts.object_bytes, out_dylib, &effective_opts)?;
    }

    Ok(artifacts)
}

/// Translates an MLIR module already in the `llvm` dialect to optimized native object bytes
/// (and optionally optimized LLVM IR text and target assembly).
pub fn emit_native_from_llvm_dialect(
    module: &melior::ir::Module<'_>,
    globals: &[dark_lang_dil::parser::ir::mlir::MlirData],
    opts: &AotOptions,
) -> Result<AotArtifacts, String> {
    emit_native_from_llvm_dialect_ex(module, globals, opts, false, true)
}

fn emit_native_from_llvm_dialect_ex(
    module: &melior::ir::Module<'_>,
    globals: &[dark_lang_dil::parser::ir::mlir::MlirData],
    opts: &AotOptions,
    external_globals: bool,
    internalize_bc: bool,
) -> Result<AotArtifacts, String> {
    unsafe {
        let is_cross = opts.target.is_some();
        {
            let _lock = TARGET_REGISTRATION.lock().unwrap_or_else(|e| e.into_inner());
            if is_cross {
                LLVM_InitializeAllTargetInfos();
                LLVM_InitializeAllTargets();
                LLVM_InitializeAllTargetMCs();
                LLVM_InitializeAllAsmPrinters();
            } else {
                if LLVM_InitializeNativeTarget() != 0 {
                    return Err("failed to initialize native LLVM target".to_owned());
                }
                if LLVM_InitializeNativeAsmPrinter() != 0 {
                    return Err("failed to initialize native LLVM asm printer".to_owned());
                }
            }
        }

        let (context, ir) = translate(module)?;
        materialize_static_data(context, ir, globals, external_globals);
        keep_frame_pointers(context, ir);

        let triple = match &opts.target {
            Some(t) => CString::new(t.triple.llvm_string())
                .map_err(|_| "invalid target triple".to_owned())?,
            None => {
                let triple_ptr = LLVMGetDefaultTargetTriple();
                let owned = CStr::from_ptr(triple_ptr).to_owned();
                LLVMDisposeMessage(triple_ptr);
                owned
            }
        };

        let mut target = std::ptr::null_mut();
        let mut failure: *mut c_char = std::ptr::null_mut();
        if LLVMGetTargetFromTriple(triple.as_ptr(), &mut target, &mut failure) != 0 {
            let why = CStr::from_ptr(failure).to_string_lossy().into_owned();
            LLVMDisposeMessage(failure);
            LLVMDisposeModule(ir);
            LLVMContextDispose(context);
            return Err(why);
        }

        let cpu_c = match &opts.cpu {
            Some(c) => CString::new(c.as_str()).map_err(|_| "invalid cpu string".to_owned())?,
            None => match &opts.target {
                Some(spec) => match spec.cpu {
                    dark_lang_features::cpu::CpuModel::Generic
                    | dark_lang_features::cpu::CpuModel::Native => CString::new("generic").unwrap(),
                    _ => CString::new(spec.cpu.as_str()).map_err(|_| "invalid cpu string".to_owned())?,
                },
                None => {
                    let ptr = LLVMGetHostCPUName();
                    let owned = CStr::from_ptr(ptr).to_owned();
                    LLVMDisposeMessage(ptr);
                    owned
                }
            },
        };
        let features_c = match &opts.features {
            Some(f) => CString::new(f.as_str()).map_err(|_| "invalid features string".to_owned())?,
            None => match &opts.target {
                Some(spec) => {
                    let mut feats: Vec<String> = Vec::new();
                    let ext = spec.vec_ext.llvm_features();
                    if !ext.is_empty() {
                        feats.push(ext.to_owned());
                    }
                    for f in &spec.features {
                        feats.push(f.clone());
                    }
                    CString::new(feats.join(","))
                        .map_err(|_| "invalid features string".to_owned())?
                }
                None => {
                    let ptr = LLVMGetHostCPUFeatures();
                    let owned = CStr::from_ptr(ptr).to_owned();
                    LLVMDisposeMessage(ptr);
                    owned
                }
            },
        };

        let codegen = match opts.opt_level {
            0 => LLVMCodeGenOptLevel::LLVMCodeGenLevelNone,
            1 => LLVMCodeGenOptLevel::LLVMCodeGenLevelLess,
            2 => LLVMCodeGenOptLevel::LLVMCodeGenLevelDefault,
            _ => LLVMCodeGenOptLevel::LLVMCodeGenLevelAggressive,
        };
        let machine = LLVMCreateTargetMachine(
            target,
            triple.as_ptr(),
            cpu_c.as_ptr(),
            features_c.as_ptr(),
            codegen,
            LLVMRelocMode::LLVMRelocPIC,
            LLVMCodeModel::LLVMCodeModelDefault,
        );
        if machine.is_null() {
            LLVMDisposeModule(ir);
            LLVMContextDispose(context);
            return Err("LLVMCreateTargetMachine returned null".to_owned());
        }

        let data_layout = LLVMCreateTargetDataLayout(machine);
        let layout_str = LLVMCopyStringRepOfTargetData(data_layout);
        LLVMSetTarget(ir, triple.as_ptr());
        LLVMSetDataLayout(ir, layout_str);

        // Merge any referenced C/C++ LLVM bitcode (`.bc`) modules right before `LLVMRunPasses`
        // for Swift-style cross-language inlining and dead-code elimination!
        if !opts.bitcode_files.is_empty() {
            if let Err(e) = crate::orc::link_bitcode_into_module(
                context,
                ir,
                triple.as_ptr(),
                layout_str,
                &opts.bitcode_files,
                internalize_bc,
            ) {
                LLVMDisposeMessage(layout_str);
                LLVMDisposeTargetData(data_layout);
                LLVMDisposeTargetMachine(machine);
                LLVMDisposeModule(ir);
                LLVMContextDispose(context);
                return Err(e);
            }
            if opts.opt_level == 0 {
                strip_objc_arc_noop_uses(ir);
            }
        }
        LLVMDisposeMessage(layout_str);
        LLVMDisposeTargetData(data_layout);

        let passes = llvm_pass_pipeline_with_lto(opts.opt_level, opts.lto);
        let pass_opts = LLVMCreatePassBuilderOptions();
        let pass_err = LLVMRunPasses(ir, passes.as_ptr(), machine, pass_opts);
        LLVMDisposePassBuilderOptions(pass_opts);
        if !pass_err.is_null() {
            LLVMDisposeTargetMachine(machine);
            LLVMDisposeModule(ir);
            LLVMContextDispose(context);
            return Err(message(pass_err));
        }
        // Re-scan after LLVM optimization/inlining in case `llvm.vscale` or scalable vectors
        // were inlined into callers on Apple Silicon SME hosts.
        if !is_cross {
            mark_streaming(context, ir);
        }

        let llvm_ir = if opts.emit_llvm.is_some() {
            let text = LLVMPrintModuleToString(ir);
            let s = CStr::from_ptr(text).to_string_lossy().into_owned();
            LLVMDisposeMessage(text);
            Some(s)
        } else {
            None
        };

        let asm = if opts.emit_asm.is_some() {
            let mut buf: LLVMMemoryBufferRef = std::ptr::null_mut();
            let mut fail: *mut c_char = std::ptr::null_mut();
            let failed = LLVMTargetMachineEmitToMemoryBuffer(
                machine,
                ir,
                LLVMCodeGenFileType::LLVMAssemblyFile,
                &mut fail,
                &mut buf,
            ) != 0;
            if failed {
                let why = CStr::from_ptr(fail).to_string_lossy().into_owned();
                LLVMDisposeMessage(fail);
                LLVMDisposeTargetMachine(machine);
                LLVMDisposeModule(ir);
                LLVMContextDispose(context);
                return Err(why);
            }
            let start = LLVMGetBufferStart(buf) as *const u8;
            let len = LLVMGetBufferSize(buf);
            let text = String::from_utf8_lossy(std::slice::from_raw_parts(start, len)).into_owned();
            LLVMDisposeMemoryBuffer(buf);
            Some(text)
        } else {
            None
        };

        let mut obj_buf: LLVMMemoryBufferRef = std::ptr::null_mut();
        let mut obj_fail: *mut c_char = std::ptr::null_mut();
        let obj_failed = LLVMTargetMachineEmitToMemoryBuffer(
            machine,
            ir,
            LLVMCodeGenFileType::LLVMObjectFile,
            &mut obj_fail,
            &mut obj_buf,
        ) != 0;
        LLVMDisposeTargetMachine(machine);
        if obj_failed {
            let why = CStr::from_ptr(obj_fail).to_string_lossy().into_owned();
            LLVMDisposeMessage(obj_fail);
            LLVMDisposeModule(ir);
            LLVMContextDispose(context);
            return Err(why);
        }
        let start = LLVMGetBufferStart(obj_buf) as *const u8;
        let len = LLVMGetBufferSize(obj_buf);
        let object_bytes = std::slice::from_raw_parts(start, len).to_vec();
        LLVMDisposeMemoryBuffer(obj_buf);
        LLVMDisposeModule(ir);
        LLVMContextDispose(context);

        Ok(AotArtifacts {
            object_bytes,
            llvm_ir,
            asm,
        })
    }
}

/// Materializes static globals (`llvm.mlir.global` string literals, lookup tables, vtables)
/// directly into the LLVM IR module so AOT `.o` files are completely self-contained and LLVM
/// can constant-fold and devirtualize through them.
unsafe fn materialize_static_data(
    context: LLVMContextRef,
    ir: LLVMModuleRef,
    globals: &[dark_lang_dil::parser::ir::mlir::MlirData],
    external_globals: bool,
) {
    unsafe {
        let i8_ty = LLVMInt8TypeInContext(context);
        let ptr_ty = LLVMPointerTypeInContext(context, 0);
        let i64_ty = LLVMInt64TypeInContext(context);
        let pw = std::mem::size_of::<usize>();

        for item in globals {
            let Ok(cname) = CString::new(item.name.as_str()) else {
                continue;
            };
            let existing = LLVMGetNamedGlobal(ir, cname.as_ptr());
            let (init_ty, init_val): (_, LLVMValueRef) = if item.relocs.is_empty() {
                let len = item.bytes.len();
                let ty = LLVMArrayType2(i8_ty, len as u64);
                let val = LLVMConstStringInContext2(
                    context,
                    item.bytes.as_ptr() as *const c_char,
                    len,
                    1, // DontNullTerminate
                );
                (ty, val)
            } else {
                let mut relocs = item.relocs.clone();
                relocs.sort_by_key(|(off, _, _)| *off);
                let mut elems: Vec<LLVMValueRef> = Vec::new();
                let mut cursor = 0usize;
                for (off, sym, addend) in &relocs {
                    if *off > cursor {
                        let slice = &item.bytes[cursor..*off];
                        elems.push(LLVMConstStringInContext2(
                            context,
                            slice.as_ptr() as *const c_char,
                            slice.len(),
                            1,
                        ));
                    }
                    let csym = CString::new(sym.as_str()).unwrap_or_default();
                    let mut target = LLVMGetNamedFunction(ir, csym.as_ptr());
                    if target.is_null() {
                        target = LLVMGetNamedGlobal(ir, csym.as_ptr());
                    }
                    if target.is_null() {
                        target = LLVMAddGlobal(ir, i8_ty, csym.as_ptr());
                    }
                    if *addend != 0 {
                        let idx = LLVMConstInt(i64_ty, *addend as u64, 1);
                        target = llvm_sys::core::LLVMConstGEP2(i8_ty, target, &mut [idx][0], 1);
                    }
                    elems.push(target);
                    cursor = off + pw;
                }
                if cursor < item.bytes.len() {
                    let slice = &item.bytes[cursor..];
                    elems.push(LLVMConstStringInContext2(
                        context,
                        slice.as_ptr() as *const c_char,
                        slice.len(),
                        1,
                    ));
                }
                let val = LLVMConstStructInContext(
                    context,
                    elems.as_mut_ptr(),
                    elems.len() as u32,
                    1, // Packed
                );
                let ty = llvm_sys::core::LLVMTypeOf(val);
                let _ = ptr_ty;
                (ty, val)
            };

            let tmp_name = CString::new(format!("{}.__aot_def", item.name)).unwrap();
            let def = LLVMAddGlobal(ir, init_ty, tmp_name.as_ptr());
            LLVMSetInitializer(def, init_val);
            LLVMSetGlobalConstant(def, i32::from(item.constant));
            if item.thread_local {
                llvm_sys::core::LLVMSetThreadLocal(def, 1);
            }
            if item.align > 0 {
                LLVMSetAlignment(def, item.align as u32);
            }
            LLVMSetLinkage(
                def,
                if external_globals {
                    LLVMLinkage::LLVMExternalLinkage
                } else {
                    LLVMLinkage::LLVMInternalLinkage
                },
            );
            if !existing.is_null() {
                LLVMReplaceAllUsesWith(existing, def);
                LLVMDeleteGlobal(existing);
            }
            LLVMSetValueName2(def, item.name.as_ptr() as *const c_char, item.name.len());
        }
    }
}

/// Links an emitted object file with a minimal C runtime shim into a standalone native executable.
/// Whether the program is for an Apple system, whose C symbols start with an underscore: the target of a `--target` build,
/// else the machine the compiler runs on.
fn targets_apple(opts: &AotOptions) -> bool {
    match &opts.target {
        Some(target) => target.triple.llvm_string().contains("-apple-"),
        None => cfg!(target_os = "macos"),
    }
}

/// The C compiler that links the program: `$DARK_CC` (a cross compiler, or a script that runs one in a container), else
/// the system's `cc`.
fn linker() -> String {
    if let Ok(cc) = std::env::var("DARK_CC")
        && !cc.is_empty()
    {
        return cc;
    }
    if Path::new("/usr/bin/cc").exists() { "/usr/bin/cc" } else { "cc" }.to_owned()
}

/// Tells Apple's `cc` what a `--target` object was made for: without it the shim is built, and the whole linked, for the
/// host (an `x86_64` program on an Apple Silicon Mac). Other hosts' `cc` may not take the option.
fn apple_target(cmd: &mut Command, opts: &AotOptions) {
    if let Some(target) = &opts.target {
        let triple = target.triple.llvm_string();
        if cfg!(target_os = "macos") && targets_apple(opts) {
            cmd.arg("-target").arg(triple);
        }
    }
}

fn link_executable(object_bytes: &[u8], out_exe: &Path, opts: &AotOptions) -> Result<(), String> {
    let pid = std::process::id();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_dir = std::env::temp_dir();
    let tmp_obj = tmp_dir.join(format!("dark_aot_{pid}_{stamp}.o"));
    let tmp_rt = tmp_dir.join(format!("dark_aot_rt_{pid}_{stamp}.c"));

    std::fs::write(&tmp_obj, object_bytes)
        .map_err(|e| format!("failed to write temporary object {}: {e}", tmp_obj.display()))?;

    let mut shim = String::from(
        r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>


void __internal_dark_bounds(const void* ptr, const void* base, uint64_t off, uint64_t len, uint64_t size) {
    (void)ptr; (void)base; (void)off; (void)len; (void)size;
}
void __internal_dark_index(uint64_t idx, uint64_t len, uint64_t a, uint64_t b) {
    (void)idx; (void)len; (void)a; (void)b;
}
void __internal_dark_escape(const void* ptr) { (void)ptr; }
void __internal_dark_check(const void* ptr, uint64_t a, uint64_t b, uint64_t c) {
    (void)ptr; (void)a; (void)b; (void)c;
}
"#,
    );
    shim.push_str(&dark_lang_dil::vm::panic::aot_runtime("exit(101)"));

    if let Some(entry) = &opts.entry_symbol
        && entry != "main"
    {
        // Escape C symbol name via `__asm__` so mangled Dark symbols like `main$0` link directly.
        let asm_sym = if targets_apple(opts) {
            format!("_{entry}")
        } else {
            entry.clone()
        };
        match opts.entry_return {
            EntryReturn::Void => {
                shim.push_str(&format!(
                    "extern void dark_entry(void) __asm__(\"{asm_sym}\");\nint main(void) {{ dark_entry(); return 0; }}\n"
                ));
            }
            EntryReturn::I32 => {
                shim.push_str(&format!(
                    "extern int32_t dark_entry(void) __asm__(\"{asm_sym}\");\nint main(void) {{ return (int)dark_entry(); }}\n"
                ));
            }
            EntryReturn::I64 => {
                shim.push_str(&format!(
                    "extern int64_t dark_entry(void) __asm__(\"{asm_sym}\");\nint main(void) {{ return (int)dark_entry(); }}\n"
                ));
            }
            EntryReturn::Start => {
                shim.push_str(&format!(
                    "extern int32_t dark_entry(int32_t, uint64_t) __asm__(\"{asm_sym}\");\nint main(int argc, char** argv) {{ return (int)dark_entry((int32_t)argc, (uint64_t)(uintptr_t)argv); }}\n"
                ));
            }
        }
    }

    std::fs::write(&tmp_rt, &shim)
        .map_err(|e| format!("failed to write temporary runtime shim {}: {e}", tmp_rt.display()))?;

    let cc = linker();
    let cc = cc.as_str();
    let mut cmd = Command::new(cc);
    cmd.arg("-O2").arg(&tmp_obj).arg(&tmp_rt);
    apple_target(&mut cmd, opts);
    for arg in &opts.link_args {
        cmd.arg(arg);
    }
    for lib in &opts.link_libs {
        if let Some(fw) = lib.strip_prefix("framework:") {
            cmd.arg("-framework").arg(fw);
            continue;
        }
        if lib == "swiftCore" && cfg!(target_os = "macos") {
            cmd.arg("-L/usr/lib/swift").arg("-lswiftCore");
            continue;
        }
        let p = Path::new(lib);
        if p.exists() {
            cmd.arg(p);
            if let Some(parent) = p.parent() {
                cmd.arg(format!("-Wl,-rpath,{}", parent.display()));
            }
        } else {
            cmd.arg(format!("-l{lib}"));
        }
    }
    cmd.arg("-o").arg(out_exe);

    let output = cmd.output();
    let _ = std::fs::remove_file(&tmp_obj);
    let _ = std::fs::remove_file(&tmp_rt);

    let output = output.map_err(|e| format!("failed to invoke linker `{cc}`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("linker `{cc}` failed:\n{stderr}"));
    }
    Ok(())
}

/// Links an emitted object file with a minimal runtime shim into a native shared library (`.dylib`/`.so`)
/// exposing all `@export` Dark functions to C, C++, Objective-C, Swift, Rust, or Python.
fn link_shared_library(object_bytes: &[u8], out_dylib: &Path, opts: &AotOptions) -> Result<(), String> {
    let pid = std::process::id();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_dir = std::env::temp_dir();
    let tmp_obj = tmp_dir.join(format!("dark_dylib_{pid}_{stamp}.o"));
    let tmp_rt = tmp_dir.join(format!("dark_dylib_rt_{pid}_{stamp}.c"));

    std::fs::write(&tmp_obj, object_bytes)
        .map_err(|e| format!("failed to write temporary object {}: {e}", tmp_obj.display()))?;

    let mut shim = String::from(r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

void __internal_dark_bounds(const void* ptr, const void* base, uint64_t off, uint64_t len, uint64_t size) {
    (void)ptr; (void)base; (void)off; (void)len; (void)size;
}
void __internal_dark_index(uint64_t idx, uint64_t len, uint64_t a, uint64_t b) {
    (void)idx; (void)len; (void)a; (void)b;
}
void __internal_dark_escape(const void* ptr) { (void)ptr; }
void __internal_dark_check(const void* ptr, uint64_t a, uint64_t b, uint64_t c) {
    (void)ptr; (void)a; (void)b; (void)c;
}
"#);
    shim.push_str(&dark_lang_dil::vm::panic::aot_runtime("abort()"));
    std::fs::write(&tmp_rt, shim)
        .map_err(|e| format!("failed to write temporary runtime shim {}: {e}", tmp_rt.display()))?;

    let cc = linker();
    let cc = cc.as_str();
    let mut cmd = Command::new(cc);
    cmd.arg("-shared").arg("-fPIC").arg("-O2").arg(&tmp_obj).arg(&tmp_rt);
    apple_target(&mut cmd, opts);
    if cfg!(target_os = "macos") {
        let abs_out = if out_dylib.is_absolute() {
            out_dylib.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(out_dylib))
                .unwrap_or_else(|_| out_dylib.to_path_buf())
        };
        cmd.arg(format!("-Wl,-install_name,{}", abs_out.display()));
    }
    for arg in &opts.link_args {
        cmd.arg(arg);
    }
    for lib in &opts.link_libs {
        if let Some(fw) = lib.strip_prefix("framework:") {
            cmd.arg("-framework").arg(fw);
            continue;
        }
        if lib == "swiftCore" && cfg!(target_os = "macos") {
            cmd.arg("-L/usr/lib/swift").arg("-lswiftCore");
            continue;
        }
        let p = Path::new(lib);
        if p.exists() {
            cmd.arg(p);
            if let Some(parent) = p.parent() {
                cmd.arg(format!("-Wl,-rpath,{}", parent.display()));
            }
        } else {
            cmd.arg(format!("-l{lib}"));
        }
    }
    cmd.arg("-o").arg(out_dylib);

    let output = cmd.output();
    let _ = std::fs::remove_file(&tmp_obj);
    let _ = std::fs::remove_file(&tmp_rt);

    let output = output.map_err(|e| format!("failed to invoke linker `{cc}`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("linker `{cc}` failed to build shared library:\n{stderr}"));
    }
    Ok(())
}

#[cfg(test)]
mod link_tests {
    use super::*;

    fn built_for(triple: &str) -> AotOptions {
        AotOptions { target: Some(dark_lang_features::target::TargetSpec::new(triple.parse().unwrap())), ..AotOptions::default() }
    }

    #[test]
    fn only_an_apple_target_puts_an_underscore_before_a_c_symbol() {
        assert!(targets_apple(&built_for("aarch64-apple-darwin")));
        assert!(targets_apple(&built_for("x86_64-apple-darwin")));
        assert!(!targets_apple(&built_for("x86_64-unknown-linux-gnu")));
        assert!(!targets_apple(&built_for("aarch64-unknown-linux-gnu")));
        // no `--target`: the machine the compiler runs on
        assert_eq!(targets_apple(&AotOptions::default()), cfg!(target_os = "macos"));
    }

    #[test]
    fn an_unknown_llvm_option_is_an_error() {
        let error = super::set_llvm_args(&["-definitely-not-an-option".to_owned()]).unwrap_err();
        assert!(error.contains("definitely-not-an-option"), "{error}");
    }
}
