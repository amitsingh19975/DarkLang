//! Source to the IR MLIR gets: lex, parse, convert, then the passes.

use std::sync::Arc;

use dark_lang_common::lexer::source_manager::SourceManager;
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_dil::{
    lexer::lex::lex,
    parser::{
        convert::convert,
        cst::parse_cst,
        ir::{
            context::Context,
            dumper::{DumpOptions, Writer},
            module::Module,
        },
        pass::{PassManager, PassRegistry, Pipeline},
        passes::{LOWER, OPTIMIZE, SPECIALIZE_FOR_MLIR, register_standard},
    },
};

/// The passes of the MLIR path, after the checks: what the modes and purity say becomes hints (`export-facts`), ownership is not MLIR's, packed structs are integers,
/// `asm.block` is `llvm.inline_asm`, and `ptr` and `struct` are the `llvm` dialect. Nothing else is lowered or optimized
/// here: MLIR does that. A generic function MLIR can hold generically stays generic (`specialize-for-mlir` made instances of the
/// others), and MLIR's `gen-specialize` makes its instances once MLIR's passes have optimized it.
pub const FOR_MLIR: &str = "flatten-symbols, flatten-modules, lower-scalable-vectors, flatten-scalable-aggregates, lower-packed, erase-generics, promote-allocs, licm-early, forward-context, devirtualize, speculate-guards, hl-egraph, pea, cell-reuse, rls, aos-to-soa, niche-simd, shaped-schedule, purity, export-facts, strip-ownership, lower-asserts, assume-ranges, compact-vtables, dedup-vtables, devirtualize, speculate-devirt-loops, dead-fields, elim-empty-structs, licm, symbol-dce, check-mlir";

/// Open-world library variant of [`FOR_MLIR`]: preserves generic templates MLIR can hold and avoids
/// closed-world assumptions (`compact-vtables`, `dedup-vtables`, `speculate-devirt-loops`, and
/// global `devirtualize`).
pub const FOR_MLIR_LIBRARY: &str = "flatten-symbols, flatten-modules, lower-scalable-vectors, flatten-scalable-aggregates, lower-packed, erase-generics-for-library, promote-allocs, licm-early, forward-context, devirtualize-local, speculate-guards, hl-egraph, pea, cell-reuse, rls, aos-to-soa, niche-simd, shaped-schedule, purity, export-facts, strip-ownership, lower-asserts, assume-ranges, dead-fields, elim-empty-structs, licm, symbol-dce, check-mlir";

/// [`FOR_MLIR`] for code that runs beside the VM on the same memory (tiering): without the passes that lay a datum out
/// again from what this build alone sees (`compact-vtables`, `dedup-vtables`, `dead-fields`, `elim-empty-structs`).
/// The VM keeps the layouts as they were written, and both sides read each other's tables and structs.
pub const FOR_MLIR_BESIDE_VM: &str = "flatten-symbols, flatten-modules, lower-scalable-vectors, flatten-scalable-aggregates, lower-packed, erase-generics, promote-allocs, licm-early, forward-context, devirtualize, speculate-guards, hl-egraph, pea, cell-reuse, rls, aos-to-soa, niche-simd, shaped-schedule, purity, export-facts, strip-ownership, lower-asserts, assume-ranges, devirtualize, speculate-devirt-loops, licm, symbol-dce, check-mlir";

/// A module that went through the passes.
pub struct Compiled {
    pub ctx: Arc<Context>,
    pub module: Module,
}

/// Runs a named pass pipeline on `module`, returning formatted diagnostics on failure.
fn run_passes(
    ctx: &Arc<Context>,
    module: &mut dark_lang_dil::parser::ir::module::Module,
    spec: &str,
) -> Result<(), String> {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(spec, &registry).map_err(|e| format!("{e}"))?;
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    manager
        .run(ctx, module, &consumer, &codes)
        .map_err(|_| capture.take())?;
    // what a successful run still has to say (a kernel that will not reach the GPU)
    let warnings = capture.take();
    if !warnings.is_empty() {
        eprint!("{warnings}");
    }
    Ok(())
}

impl Compiled {
    /// Lowers the IR in place for the VM (the lowering the VM gets: `LOWER`). Do it after the MLIR module has been built from the IR
    /// ([`crate::build::build`] does not change the IR, so the IR needs no copy for either path). The VM runs no generic code, so the
    /// generic functions left to MLIR are specialized here first.
    pub fn lower_for_vm(&mut self) -> Result<(), String> {
        run_passes(&self.ctx, &mut self.module, &format!("specialize, simplify-instances, {LOWER}"))
    }

    /// The module as text, for looking at (the JIT builds its MLIR module directly: see [`crate::build`]).
    pub fn text(&self) -> String {
        let mut out = String::new();
        Writer::with_options(
            &mut out,
            DumpOptions {
                mlir: true,
                ..DumpOptions::default()
            },
        )
        .write_module(&self.ctx, &self.module)
        .expect("writing to a string");
        out
    }
}

/// Who sees what a build makes: that decides which passes may change it.
#[derive(Clone, Copy)]
enum World {
    /// This is the whole program.
    Closed,
    /// A library: a generic function MLIR holds stays for the programs that import it (`erase-generics-for-library`).
    Library,
    /// The VM runs the same program on the same memory.
    BesideVm,
}

/// Compiles `src` for the machine it runs on (the JIT is native: no triple to name); the diagnostics are the error.
pub fn compile(src: &str) -> Result<Compiled, String> {
    compile_with(src, None, false, World::Closed)
}

/// [`compile`], and with `check` a call before each `llvm.load` and `llvm.store` that asks the runtime whether the access is to memory the program has (the
/// `check-accesses` pass; the declaration of what it calls is added after the program's last line, so nothing it wrote moves).
pub fn compile_checked(src: &str, check: bool) -> Result<Compiled, String> {
    compile_with(src, None, check, World::Closed)
}

/// [`compile`] for another machine (a triple), to look at the IR it gets there: JIT code only runs on the machine it is built for.
pub fn compile_for(src: &str, triple: &str) -> Result<Compiled, String> {
    compile_with(src, Some(triple), false, World::Closed)
}

/// A program for the JIT: source text, or a module the [`dark_lang_dil::builder::Builder`] made, which needs no parsing.
///
/// ```ignore
/// let built = builder.finish()?;
/// vm.add_built(&built)?;                         // the VM takes the module as it is
/// let tiering = Tiering::start(runtime, &built, policy)?;   // so does the JIT
/// ```
#[derive(Clone)]
pub enum Program {
    Text(String),
    Built(dark_lang_dil::builder::Built),
}

impl From<&str> for Program {
    fn from(s: &str) -> Program {
        Program::Text(s.to_owned())
    }
}

impl From<&String> for Program {
    fn from(s: &String) -> Program {
        Program::Text(s.clone())
    }
}

impl From<String> for Program {
    fn from(s: String) -> Program {
        Program::Text(s)
    }
}

impl From<&dark_lang_dil::builder::Built> for Program {
    fn from(b: &dark_lang_dil::builder::Built) -> Program {
        Program::Built(b.clone())
    }
}

impl From<(Arc<Context>, Module)> for Program {
    /// A unit: the module that absorbing (`Module::absorb_module`) or linking (`link_dilm`) made of several, with the context they were made in.
    fn from((ctx, module): (Arc<Context>, Module)) -> Program {
        Program::Built(dark_lang_dil::builder::Built { ctx, module })
    }
}

impl Program {
    /// A program made of several modules: `module` is the one that absorbed the others (all lexed with `ctx`'s value store, see
    /// `dark_lang_dil::vm::parse_module`). It is a [`Program::Built`] like any module made without text, so `Tiering::start` takes it as it is and
    /// the VM can take a clone of the same module (`Vm::add_module`).
    pub fn unit(ctx: Arc<Context>, module: Module) -> Program {
        (ctx, module).into()
    }

    /// Whether the program has any of these ops (by name).
    pub fn mentions(&self, ops: &[&str]) -> bool {
        match self {
            Program::Text(text) => ops.iter().any(|o| text.contains(o)),
            Program::Built(built) => built
                .module
                .ops
                .iter()
                .any(|(_, op)| ops.contains(&built.module.get_string(op.name))),
        }
    }

    /// The program through the checks and the passes of the MLIR path, for the machine this runs on.
    pub fn compile(&self, check: bool) -> Result<Compiled, String> {
        self.compile_in(None, check, World::Closed)
    }

    /// [`Self::compile`] for code that runs beside the VM ([`FOR_MLIR_BESIDE_VM`]): what the tiering JIT compiles.
    pub fn compile_beside_vm(&self, check: bool) -> Result<Compiled, String> {
        self.compile_in(None, check, World::BesideVm)
    }

    /// Like [`Self::compile`], targeting an explicit [`dark_lang_features::target::TargetSpec`]
    /// when `target` is `Some(...)` (or the host machine when `None`).
    pub fn compile_for_target(
        &self,
        target: Option<&dark_lang_features::target::TargetSpec>,
        check: bool,
    ) -> Result<Compiled, String> {
        self.compile_in(target, check, World::Closed)
    }

    fn compile_in(
        &self,
        target: Option<&dark_lang_features::target::TargetSpec>,
        check: bool,
        world: World,
    ) -> Result<Compiled, String> {
        match self {
            Program::Text(text) => {
                compile_with(text, target.map(|t| t.to_string()).as_deref(), check, world)
            }
            Program::Built(built) => {
                let mut module = built.module.clone();
                module.target = target
                    .cloned()
                    .unwrap_or_else(|| dark_lang_features::target::TargetSpec::host(true));
                run_pipeline(built.ctx.clone(), module, check, world)
            }
        }
    }
}

fn compile_with(
    src: &str,
    target: Option<&str>,
    check: bool,
    world: World,
) -> Result<Compiled, String> {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let ctx = Arc::new(Context::new());
    let store = ctx.value_store().clone();
    let source = Arc::new(SourceManager::from_string("<input>", src.to_owned()));
    let codes = dark_lang_diagnostics::code_registry();

    let buf = lex(store, source, consumer.clone(), codes.clone());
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
    run_pipeline(ctx, converted.module, check, world)
}

/// A module that is made (parsed with `vm::parse_module`, or built) through the checks and the passes of the MLIR path, as [`compile`] does for text.
pub fn compile_module(
    ctx: Arc<Context>,
    module: dark_lang_dil::parser::ir::module::Module,
) -> Result<Compiled, String> {
    run_pipeline(ctx, module, false, World::Closed)
}

/// A library through the checks and the passes of the MLIR path, as [`compile_module`] does, except that a generic function MLIR holds stays when
/// nothing in it calls it: it is for the programs that import the library (a `.dilm` file keeps it as MLIR too, see `crate::dilm`).
pub fn compile_library(
    ctx: Arc<Context>,
    module: dark_lang_dil::parser::ir::module::Module,
) -> Result<Compiled, String> {
    run_pipeline(ctx, module, false, World::Library)
}

/// The standard checks and the passes of the MLIR path on a module that is made (parsed or built).
fn run_pipeline(
    ctx: Arc<Context>,
    mut module: dark_lang_dil::parser::ir::module::Module,
    check: bool,
    world: World,
) -> Result<Compiled, String> {
    // what an op costs on the target is what LLVM says it costs there (the e-graph of `simplify` asks)
    crate::costs::install();
    // what the runtime provides (the allocator, the memory checks) resolves in the checks and is declared where the code is built: nothing is added to the program
    module.export_symbols(dark_lang_dil::vm::runtime_symbols());
    // the standard checks, with only the specialization MLIR cannot do itself
    let for_mlir = match world {
        World::Closed => FOR_MLIR,
        World::Library => FOR_MLIR_LIBRARY,
        World::BesideVm => FOR_MLIR_BESIDE_VM,
    };
    let has_gpu_rt = module
        .region(module.op(module.root).regions[0])
        .blocks
        .first()
        .is_some_and(|&blk| {
            module.block_ops(blk).any(|op| {
                let d = module.op(op);
                module.get_string(d.name) == "func.func"
                    && dark_lang_common::index::Index::is_valid(&d.sym_name)
                    && module.get_ident(d.sym_name) == "__dark_gpu_launch"
            })
        });
    if has_gpu_rt && let Some((before_sched, after_sched)) = for_mlir.split_once("shaped-schedule, ") {
        let part1 = if check {
            format!("{OPTIMIZE}, {SPECIALIZE_FOR_MLIR}, check-accesses, {before_sched}shaped-schedule, linalg-to-gpu")
        } else {
            format!("{OPTIMIZE}, {SPECIALIZE_FOR_MLIR}, {before_sched}shaped-schedule, linalg-to-gpu")
        };
        run_passes(&ctx, &mut module, &part1)?;
        precompute_aot_msl(&ctx, &mut module);
        let part2 = format!("gpu-to-runtime, {after_sched}");
        run_passes(&ctx, &mut module, &part2)?;
        return Ok(Compiled { ctx, module });
    }
    let spec = if check {
        format!("{OPTIMIZE}, {SPECIALIZE_FOR_MLIR}, check-accesses, {for_mlir}")
    } else {
        format!("{OPTIMIZE}, {SPECIALIZE_FOR_MLIR}, {for_mlir}")
    };
    run_passes(&ctx, &mut module, &spec)?;
    Ok(Compiled { ctx, module })
}

/// Clones `module`, runs the VM lowering pipeline on the clone so `gpu.launch` bodies are in the
/// canonical lowered form `gpu-metal::msl` expects (inlined helpers, mem2reg, sroa, raw pointers),
/// emits AOT MSL for each `gpu.launch`, and hands the artifacts to `gpu-to-runtime`.
fn precompute_aot_msl(ctx: &Arc<Context>, module: &mut dark_lang_dil::parser::ir::module::Module) {
    use dark_lang_dil::parser::ir::attr::AttrValue;
    use dark_lang_dil::parser::ir::loc::TokenSpanIndex;
    use dark_lang_dil::parser::passes::{call_msl_emitter, has_msl_emitter, set_precomputed_msl};

    if !has_msl_emitter() {
        return;
    }
    let launches: Vec<dark_lang_dil::parser::ir::ids::OpId> = module
        .ops
        .iter()
        .filter_map(|(id, op)| (module.get_string(op.name) == "gpu.launch").then_some(id))
        .collect();
    if launches.is_empty() {
        return;
    }
    let key = module.intern_string("gpu_aot_id");
    for (idx, &op) in launches.iter().enumerate() {
        let iv = module.intern_int(idx as i128);
        let attr = ctx.intern_attr(AttrValue::Int(iv, TokenSpanIndex::INVALID));
        let mut items = match ctx.get_attr(module.op(op).attrs) {
            Some(AttrValue::Dict(existing, _)) => existing.clone(),
            _ => Vec::new(),
        };
        items.push((key, attr));
        let new_dict = ctx.intern_attr(AttrValue::Dict(items, TokenSpanIndex::INVALID));
        module.op_mut(op).attrs = new_dict;
    }
    let mut gpu_mod = module.clone();
    let vm_lower = "inline-gpu-launches, lower-gen, licm, lower-control-vm, simplify-cfg, promote-allocs, split-slots, mem2reg, lower-vm, convert-memref-types, sroa, hoist-gpu-extracts, strip-ownership, gvn, simplify, simplify-cfg, hoist-gpu-extracts, gvn";
    if run_passes(ctx, &mut gpu_mod, vm_lower).is_err() {
        return;
    }
    let Ok(metal_target) = "air64-apple-macosx".parse::<dark_lang_features::target::TargetSpec>() else {
        return;
    };
    let mut map = std::collections::HashMap::new();
    for (op_id, op_data) in gpu_mod.ops.iter() {
        if gpu_mod.get_string(op_data.name) != "gpu.launch" {
            continue;
        }
        let aot_id = match ctx.get_attr(op_data.attrs) {
            Some(AttrValue::Dict(items, _)) => items.iter().find_map(|&(k, v)| {
                if gpu_mod.get_string(k) == "gpu_aot_id" {
                    if let Some(AttrValue::Int(id, _)) = ctx.get_attr(v) {
                        return gpu_mod.get_int(*id).map(|n| n as u64);
                    }
                }
                None
            }),
            _ => None,
        };
        let Some(id) = aot_id else { continue };
        let Some(emitted) = call_msl_emitter(ctx, &gpu_mod, op_id, &metal_target) else { continue };
        let mut art = match emitted {
            Ok(art) => art,
            Err(why) => {
                map.insert(id, Err(why));
                continue;
            }
        };
        {
            let mut resolved = Vec::with_capacity(art.param_values.len());
            let mut all_ok = true;
            for &pv in &art.param_values {
                if let Some(src) = resolve_aot_param(ctx, module, launches[id as usize], &gpu_mod, pv) {
                    resolved.push(src);
                } else {
                    if std::env::var_os("DARK_GPU_DEBUG").is_some() {
                        if let dark_lang_dil::parser::ir::value::ValueDef::OpResult { op } = gpu_mod.value(pv).def {
                            let mut buf = String::new();
                            let _ = dark_lang_dil::parser::ir::dumper::Writer::new(&mut buf)
                                .write_op(ctx, &gpu_mod, op);
                            eprintln!("[gpu-aot] unresolved param for kernel {id}: {buf}");
                        } else {
                            eprintln!("[gpu-aot] unresolved block-arg param for kernel {id}: {pv:?}");
                        }
                    }
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                art.param_sources = resolved;
                map.insert(id, Ok(art));
            } else {
                map.insert(id, Err("a value it captures has no source outside the kernel".to_owned()));
            }
        }
    }
    set_precomputed_msl(map);
}

fn resolve_aot_param(
    ctx: &Context,
    orig: &dark_lang_dil::parser::ir::module::Module,
    launch: dark_lang_dil::parser::ir::ids::OpId,
    gpu_mod: &dark_lang_dil::parser::ir::module::Module,
    pv: dark_lang_dil::parser::ir::ids::ValueId,
) -> Option<dark_lang_dil::parser::passes::AotParamSource> {
    use dark_lang_dil::parser::ir::attr::AttrValue;
    use dark_lang_dil::parser::ir::types::Type;
    use dark_lang_dil::parser::ir::value::ValueDef;
    use dark_lang_dil::parser::passes::AotParamSource;

    // a value of the original can be handed to the launch only if it is there at the launch. The same id in the clone is not
    // enough: a freed slot is reused under a new generation, and the clone's passes move ops above where the original has them
    let dominance = dark_lang_dil::parser::analysis::DominanceInfo::default();
    let at_launch = |v| orig.values.contains(v) && dominance.value_dominates(orig, v, launch);

    let def = match gpu_mod.value(pv).def {
        ValueDef::OpResult { op } => Some(op),
        _ => None,
    };
    // a number needs no value of the original at all
    if let Some(op) = def
        && gpu_mod.get_string(gpu_mod.op(op).name) == "arith.constant"
        && let Some(AttrValue::Dict(items, _)) = ctx.get_attr(gpu_mod.op(op).attrs)
        && let Some(n) = items.iter().find(|&&(k, _)| gpu_mod.get_string(k) == "value").and_then(|&(_, v)| {
            let number = match ctx.get_attr(v) {
                Some(AttrValue::Typed { value, .. }) => ctx.get_attr(*value),
                other => other,
            };
            match number {
                Some(AttrValue::Int(id, _)) => gpu_mod.get_int(*id),
                _ => None,
            }
        })
    {
        return Some(AotParamSource::ConstI64(n as i64));
    }
    if at_launch(pv) {
        return Some(AotParamSource::Direct(pv));
    }
    let op = def?;
    let d = gpu_mod.op(op);
    match gpu_mod.get_string(d.name) {
        "array.extract" => {
            let arr_val = d.operands.first()?.value;
            let dim_idx = match ctx.get_attr(d.attrs) {
                Some(AttrValue::Dict(items, _)) => items.iter().find_map(|&(k, v)| {
                    let key = gpu_mod.get_string(k);
                    if key == "field" || key == "index" {
                        match ctx.get_attr(v) {
                            Some(AttrValue::Int(id, _)) => gpu_mod.get_int(*id).map(|n| n as usize),
                            Some(AttrValue::Str(s, _)) => gpu_mod.get_string(*s).parse::<usize>().ok(),
                            _ => None,
                        }
                    } else {
                        None
                    }
                }),
                _ => None,
            }?;
            let ValueDef::OpResult { op: arr_op } = gpu_mod.value(arr_val).def else {
                return None;
            };
            let ad = gpu_mod.op(arr_op);
            if gpu_mod.get_string(ad.name) != "struct.extract" {
                return None;
            }
            let field_is_sizes = match ctx.get_attr(ad.attrs) {
                Some(AttrValue::Dict(items, _)) => items.iter().any(|&(k, v)| {
                    gpu_mod.get_string(k) == "field"
                        && matches!(ctx.get_attr(v), Some(AttrValue::Str(s, _)) if gpu_mod.get_string(*s) == "sizes")
                }),
                _ => false,
            };
            if !field_is_sizes {
                return None;
            }
            let memref = ad.operands.first()?.value;
            if at_launch(memref)
                && matches!(ctx.get_type(orig.value(memref).ty.base()), Some(Type::Memref { .. }))
            {
                return Some(AotParamSource::MemRefDim { memref, dim: dim_idx });
            }
            // Check if `memref` was loaded via `llvm.load` from a pointer/gep chain rooted in `orig`.
            if let ValueDef::OpResult { op: load_op } = gpu_mod.value(memref).def
                && gpu_mod.get_string(gpu_mod.op(load_op).name) == "llvm.load"
            {
                let mut cur_ptr = gpu_mod.op(load_op).operands.first()?.value;
                let mut deref_offsets_rev: Vec<Option<i64>> = Vec::new();
                for _ in 0..4 {
                    if at_launch(cur_ptr) {
                        deref_offsets_rev.reverse();
                        // Reconstruct the 1D dynamic memref type `memref<?xi8>` (only `sizes[dim]` is read by `memref.dim`,
                        // and `sizes` sits at the same struct offset for any 1D memref of the same rank).
                        let rank = match ctx.get_type(gpu_mod.value(arr_val).ty.base()) {
                            Some(Type::Array { len: dark_lang_dil::parser::ir::types::Dim::Fixed(n), .. }) => *n as usize,
                            _ => 1,
                        };
                        let i8_ty = ctx.intern_type(Type::Integer(8));
                        let dims = std::iter::repeat_n(
                            dark_lang_dil::parser::ir::types::Dim::Dynamic,
                            rank,
                        )
                        .collect();
                        let memref_ty = ctx.intern_type(Type::Memref {
                            elem: i8_ty,
                            dims,
                            attrs: dark_lang_dil::parser::ir::ids::AttrId::INVALID,
                        });
                        return Some(AotParamSource::LoadMemRefDim {
                            base: cur_ptr,
                            deref_offsets: deref_offsets_rev,
                            memref_ty,
                            dim: dim_idx,
                        });
                    }
                    let ValueDef::OpResult { op: p_op } = gpu_mod.value(cur_ptr).def else {
                        break;
                    };
                    let pd = gpu_mod.op(p_op);
                    if gpu_mod.get_string(pd.name) == "llvm.load" {
                        let inner = pd.operands.first()?.value;
                        if let ValueDef::OpResult { op: g_op } = gpu_mod.value(inner).def
                            && gpu_mod.get_string(gpu_mod.op(g_op).name) == "llvm.getelementptr"
                        {
                            let gd = gpu_mod.op(g_op);
                            let byte_off = match ctx.get_attr(gd.attrs) {
                                Some(AttrValue::Dict(items, _)) => items.iter().find_map(|&(k, v)| {
                                    if gpu_mod.get_string(k) == "rawConstantIndices" {
                                        if let Some(AttrValue::DenseArray { values, .. }) = ctx.get_attr(v) {
                                            if let Some(AttrValue::Int(id, _)) = values.first() {
                                                return gpu_mod.get_int(*id).map(|n| n as i64);
                                            }
                                        }
                                    }
                                    None
                                }),
                                _ => None,
                            };
                            if let Some(off) = byte_off {
                                deref_offsets_rev.push(Some(off));
                                cur_ptr = gd.operands.first()?.value;
                                continue;
                            }
                        }
                        deref_offsets_rev.push(None);
                        cur_ptr = inner;
                        continue;
                    }
                    break;
                }
            }
            None
        }
        "llvm.load" => {
            let ptr = d.operands.first()?.value;
            let ty = gpu_mod.value(pv).ty;
            if at_launch(ptr) {
                return Some(AotParamSource::LoadScalar { ptr, ty });
            }
            None
        }
        _ => None,
    }
}

/// Both lowerings of one program: the MLIR module for the JIT, built from the IR as it is, and the IR lowered in place for the VM afterwards.
pub struct Both<'c> {
    pub mlir: melior::ir::Module<'c>,
    pub vm: Compiled,
}

/// Source through the checks, then MLIR first and the VM lowering second, with no copy of the IR in between.
pub fn compile_both<'c>(context: &'c melior::Context, src: &str) -> Result<Both<'c>, String> {
    let mut vm = compile(src)?;
    let mlir = crate::build::build(context, &vm)?;
    vm.lower_for_vm()?;
    Ok(Both { mlir, vm })
}

/// Puts the memory checks into a module that is already lowered for the VM (`check-accesses-in-place`, then `assume-ranges`): the copy a hot loop is continued
/// from when the code is checked. A `memref` access was made a `ptr` access by the lowering, so it is asked about as one (its index is not).
pub fn instrument(
    ctx: &Arc<Context>,
    module: &mut dark_lang_dil::parser::ir::module::Module,
) -> Result<(), String> {
    run_passes(ctx, module, "check-accesses-in-place, lower-asserts, assume-ranges")
}

/// The optimizing passes the VM does not run (it starts fast): what the JIT does to a copy of the VM's module before it builds the MLIR, so a struct (a
/// memref's descriptor) is taken apart and the code is simplified. MLIR and LLVM do the rest.
pub fn optimize(
    ctx: &Arc<Context>,
    module: &mut dark_lang_dil::parser::ir::module::Module,
) -> Result<(), String> {
    run_passes(ctx, module, "sroa, simplify, simplify-cfg")
}

/// Makes the asserts of a module that is already lowered for the VM (and is not instrumented) into branches to panics, as the code for a backend needs.
pub fn lower_asserts(
    ctx: &Arc<Context>,
    module: &mut dark_lang_dil::parser::ir::module::Module,
) -> Result<(), String> {
    run_passes(ctx, module, "lower-asserts")
}

#[cfg(test)]
mod aot_param_tests {
    use dark_lang_dil::parser::passes::AotParamSource;

    /// The clone a kernel is compiled from may have a value above the launch that the original defines below it.
    #[test]
    fn a_launch_is_handed_only_what_is_there_at_the_launch() {
        let compiled = super::compile(
            "func.func @f(%n: index) -> index {\n %early = arith.addi %n, %n : index\n %here = arith.muli %early, %early : index\n \
             %late = arith.subi %here, %n : index\n %eight = arith.constant 8 : index\n %r = arith.addi %late, %eight : index\n func.return %r : index\n}",
        )
        .expect("compiles");
        let (ctx, module) = (&compiled.ctx, &compiled.module);
        let made_by = |name: &str| {
            module
                .ops
                .iter()
                .find(|(_, op)| module.get_string(op.name) == name)
                .map(|(id, op)| (id, op.results[0].0))
                .expect(name)
        };
        let (here, _) = made_by("arith.muli");
        let resolve = |value| super::resolve_aot_param(ctx, module, here, module, value);
        let early = made_by("arith.addi").1;
        assert!(matches!(resolve(early), Some(AotParamSource::Direct(v)) if v == early));
        assert!(resolve(made_by("arith.subi").1).is_none());
        assert!(matches!(resolve(made_by("arith.constant").1), Some(AotParamSource::ConstI64(8))));
    }
}
