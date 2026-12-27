//! `dark` CLI — drives the new event-based parser: lex → CST (IR lowering pending).
//!
//! The previous pipeline (old parser + passes) is preserved in `old_main.rs`
//! (an orphan reference file, not built).

use dark_lang_dil::parser::cst::CstOps;
use std::{path::Path, sync::Arc};

use clap::{Parser, ValueEnum};
use dark_lang_common::lexer::source_manager::SourceManager;
use dark_lang_diagnostics::consumer::{ColorChoice, Consumer, StreamConsumer};
use dark_lang_dil::{
    instrument::{
        ChromeTraceHook, Instrument, Instrumentation, IrPrintHook, PhaseEvent, PrintFilter,
        StatisticsHook, TimingHook,
    },
    lexer::lex::lex_with,
    parser::{
        convert::convert_with,
        cst::{parallel::ParallelConfig, parse_cst_with},
        ir::{context::Context, dumper::Writer},
        pass::{PassManager, PassRegistry, Pipeline},
        passes::{LOWER, STANDARD, register_standard},
    },
};

/// The front end allocates many small nodes from several threads; mimalloc keeps that cheap.
/// Small allocations from mimalloc (fast, scales across threads); big ones, the token, tree and
/// IR arrays and their per-chunk pieces, straight from the system, which gives them back to the
/// OS when they are freed instead of keeping them around for the next allocation of the size:
/// the front end frees as much as it allocates in its first phases, and the retained memory
/// would add to the peak of the later ones.
struct Allocator;

/// Allocations at least this big go to the system.
const BIG: usize = 256 * 1024;

unsafe impl std::alloc::GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        unsafe {
            if layout.size() >= BIG {
                std::alloc::System.alloc(layout)
            } else {
                mimalloc::MiMalloc.alloc(layout)
            }
        }
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        unsafe {
            if layout.size() >= BIG {
                std::alloc::System.alloc_zeroed(layout)
            } else {
                mimalloc::MiMalloc.alloc_zeroed(layout)
            }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe {
            if layout.size() >= BIG {
                std::alloc::System.dealloc(ptr, layout)
            } else {
                mimalloc::MiMalloc.dealloc(ptr, layout)
            }
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        unsafe {
            match (layout.size() >= BIG, new_size >= BIG) {
                (true, true) => std::alloc::System.realloc(ptr, layout, new_size),
                (false, false) => mimalloc::MiMalloc.realloc(ptr, layout, new_size),
                _ => {
                    // changes sides: a new block, the contents moved, the old one freed
                    let new_layout =
                        std::alloc::Layout::from_size_align_unchecked(new_size, layout.align());
                    let new = self.alloc(new_layout);
                    if !new.is_null() {
                        std::ptr::copy_nonoverlapping(ptr, new, layout.size().min(new_size));
                        self.dealloc(ptr, layout);
                    }
                    new
                }
            }
        }
    }
}

#[global_allocator]
static ALLOC: Allocator = Allocator;

/// `--accounting`.
/// `--panic`
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum PanicArg {
    Full,
    Short,
}

#[derive(Clone, Copy, ValueEnum)]
enum AccountingArg {
    Full,
    Counters,
    Off,
}

#[derive(Clone, Copy, ValueEnum)]
enum DocFormatArg {
    Html,
    Md,
    Json,
}

#[cfg(feature = "run")]
impl From<AccountingArg> for dark_lang_dil::vm::heap::Accounting {
    fn from(a: AccountingArg) -> Self {
        match a {
            AccountingArg::Full => Self::Full,
            AccountingArg::Counters => Self::Counters,
            AccountingArg::Off => Self::Off,
        }
    }
}

/// The libraries a `.dk` program gets without importing them (frontend-syntax.md section 14).
#[derive(Clone, Copy, ValueEnum)]
enum LibArg {
    /// `core` and `std`.
    Std,
    /// `core` only: no stdlib.
    Core,
    /// Neither: no forms and no types but the IR's.
    None,
}

#[derive(Parser)]
#[command(name = "dark", about = "Dark IR compiler")]
struct Args {
    /// Path to a `.dil` source file, or a `.dk` program for the front end.
    input: String,

    /// For a `.dk` program: the libraries every file gets without importing them.
    #[arg(long, value_enum, default_value_t = LibArg::Std)]
    lib: LibArg,

    /// For a `.dk` program: check the libraries' function bodies too, not only the program's.
    #[arg(long, default_value_t = false)]
    check_lib: bool,

    /// For a `.dk` program: the folder holding the libraries (`core/`, `std/`). Without it, `DARK_LIB_DIR`.
    #[arg(long, value_name = "DIR")]
    lib_dir: Option<String>,

    /// Print the CST.
    #[arg(long, default_value_t = false)]
    dump_cst: bool,

    /// Convert the CST to IR and print it.
    #[arg(long, default_value_t = false)]
    dump_ir: bool,

    /// On `.dk` files: print the generated single code-expansion file (`.dark/expansions.dk`).
    #[arg(long, default_value_t = false)]
    dump_expansions: bool,

    /// Worker threads for parsing and conversion: 0 uses every core, 1 runs sequentially.
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Print per-phase timing and counters for lex → CST → IR.
    #[arg(long, default_value_t = false)]
    trace: bool,

    /// Print where the time went: phases, then each pass (wall and cpu) with its analyses.
    #[arg(long, default_value_t = false)]
    timing: bool,

    /// Print the counters passes kept (what they folded, erased, replaced).
    #[arg(long, default_value_t = false)]
    stats: bool,

    /// Write a Chrome trace (chrome://tracing, ui.perfetto.dev) of phases, passes and analyses.
    #[arg(long, value_name = "FILE")]
    trace_file: Option<String>,

    /// Print the IR before the named pass (repeatable; `all` for every pass).
    #[arg(long, value_name = "PASS")]
    print_ir_before: Vec<String>,

    /// Print the IR after the named pass (repeatable; `all` for every pass).
    #[arg(long, value_name = "PASS")]
    print_ir_after: Vec<String>,

    /// With --print-ir-after, only for passes that changed something.
    #[arg(long, default_value_t = false)]
    print_ir_after_change: bool,

    /// Run the rest of the pipeline after a pass fails, to report more problems at once.
    #[arg(long, default_value_t = false)]
    keep_going: bool,

    /// With `--check`: run only the first pipeline (check, optimize), without specializing.
    #[arg(long, default_value_t = false)]
    no_specialize: bool,

    /// With `--check`: after specializing, remove the generic functions nothing calls (for a
    /// program compiled whole; leave it off for a library).
    #[arg(long, default_value_t = false)]
    erase_generics: bool,

    /// With `--check`: after the checks, lower structured control flow to blocks and branches and
    /// turn the stack slots that are only loaded and stored into values. For what runs the IR itself
    /// (the VM, a debug build): leave it off to hand the checked IR to MLIR as it is.
    #[arg(long, default_value_t = false)]
    lower: bool,

    /// Write what the modes and purity tell a backend as hints on the IR (`noalias`, `readonly`, `nocapture`, `memory`), for IR
    /// that goes to MLIR or Cranelift as it is.
    #[arg(long, default_value_t = false)]
    export_facts: bool,

    /// Check the types after every pass, so a pass that breaks them is the one named.
    #[arg(long, default_value_t = false)]
    verify_each: bool,

    /// Make another module part of the program as `module ALIAS { … }`: a `.dilm` file (only the items the program reaches are read) or a `.dil` source. Repeat it
    /// for more. Used by the checks, the dumps and `--run`.
    #[arg(long = "import", value_name = "ALIAS=PATH")]
    imports: Vec<String>,

    /// Write the program, as it is after the passes of `--check` or `--pipeline` (or as read, with neither), to a `.dilm` file other programs can `--import`.
    #[arg(long, value_name = "PATH")]
    emit_dilm: Option<String>,

    /// Check the IR: the standard pipeline (structure, target selection, constant folding, then
    /// every dialect's own checks).
    #[arg(long, default_value_t = false)]
    check: bool,

    /// On `.dk` files: check doc comments for detached `///`, misplaced `//!`, duplicate return
    /// docs, invalid `@doc(...)`, and broken intra-doc links.
    #[arg(long, default_value_t = false)]
    check_docs: bool,

    /// On `.dk` files: run all fenced ```dark doctests in-process on the VM (escalating to
    /// `--internal-vm-worker` subprocess isolation automatically when needed).
    #[arg(long, default_value_t = false)]
    doctest: bool,

    /// With `--doctest`: only run doctests whose name contains this substring.
    #[arg(long, value_name = "SUBSTR")]
    doctest_filter: Option<String>,

    /// On `.dk` files: discover `#[test]` functions, compile a native test binary, and run each test in its own process.
    #[arg(long, default_value_t = false)]
    test: bool,

    /// With `--test`: only run tests whose name contains this substring.
    #[arg(long, value_name = "SUBSTR")]
    test_filter: Option<String>,

    /// With `--test`: skip tests marked `#[test(slow = true)]`.
    #[arg(long, default_value_t = false)]
    skip_slow: bool,

    /// On `.dk` files: generate documentation into `DIR` (HTML with search index, Markdown, or JSON).
    #[arg(long = "doc", value_name = "DIR")]
    doc_out: Option<String>,

    /// With `--doc`: output format (`html`, `md`, or `json`).
    #[arg(long, value_enum, default_value_t = DocFormatArg::Html)]
    doc_format: DocFormatArg,

    /// With `--doc`: do not open the HTML site in the browser.
    #[arg(long, default_value_t = false)]
    no_open: bool,

    /// Passes to run on the IR, as text: `verify-structure, func(cse, dce)`. Instead of --check.
    #[arg(long, value_name = "PIPELINE")]
    pipeline: Option<String>,

    /// Run this function of the program instead of compiling it: in the VM (the result is printed), or with `--debug`, `--diff` or `--native` under the matching tool.
    #[arg(long, value_name = "FUNCTION")]
    run: Option<String>,

    /// An argument of the function `--run` calls (an integer or a float); repeat it for more.
    #[arg(long = "arg", value_name = "VALUE", allow_hyphen_values = true)]
    run_args: Vec<String>,

    /// With `--run`: open the terminal debugger on the function.
    #[arg(long, default_value_t = false, requires = "run")]
    debug: bool,

    /// With `--run`: run a Debug Adapter Protocol (DAP) server over stdin/stdout (for Neovim/VS Code/Zed).
    #[arg(long, default_value_t = false, requires = "run", conflicts_with_all = ["debug", "diff", "native"])]
    dap: bool,

    /// With `--run`: run the function in the VM and in the JIT and report the first value on which they differ.
    #[arg(
        long,
        default_value_t = false,
        requires = "run",
        conflicts_with = "debug"
    )]
    diff: bool,

    /// With `--run`: run the function in the JIT with its code registered for `lldb`/`gdb`.
    #[arg(long, default_value_t = false, requires = "run", conflicts_with_all = ["debug", "diff"])]
    native: bool,

    /// The LLVM optimization level (0 to 3) of native code, for `--diff`, `--native` and the debugger's native tabs.
    #[arg(long, value_name = "N", default_value_t = 2)]
    opt: u8,

    /// With `--run`: compile every function with the JIT before the run, so the first call is native (not when it gets hot). With `--check-memory` the native
    /// code is checked, and a refused access comes back as the error of the call.
    #[arg(
        long,
        default_value_t = false,
        requires = "run",
        conflicts_with = "no_jit"
    )]
    jit_eager: bool,

    /// With `--run`: the device the `gpu.launch`es run on, as a target triple (`nvptx64-nvidia-cuda:sm_90`, `amdgcn-amd-amdhsa:gfx942`,
    /// `air64-apple-macosx`, `spirv64-unknown-vulkan1.3`, or `native` for the CPU). There is no fallback when it is named; a launch's own `target`
    /// attribute wins. Without it the first device that can run the kernel does (the GPUs, then the CPU).
    #[arg(long, value_name = "TRIPLE", requires = "run")]
    gpu: Option<String>,

    /// With `--run`: interpret only (no JIT for hot functions and loops).
    #[arg(long, default_value_t = false, requires = "run")]
    no_jit: bool,

    /// With `--run`: check every load and store against the heap's blocks (out of bounds, use after free, reads of bytes never written). The JIT's code is checked too (`ptr` and `memref` accesses); a hot loop stays in the interpreter.
    #[arg(long, default_value_t = false, requires = "run")]
    check_memory: bool,

    /// With `--run`: how much the heap keeps account of. `full` (the default for a debug build) has the heap functions (`malloc`, `free`...) know every
    /// block (leak report with stacks, bad frees); `counters` only counts (how much was never freed, not which); `off` goes straight to the allocator (the default for `--release`).
    /// `--check-memory` needs `full` and turns it on.
    #[arg(long, value_enum, requires = "run")]
    accounting: Option<AccountingArg>,

    /// With `--run` or AOT (`-o`/`--emit-obj`): release build (`-O3`, `--accounting off`, disables `safetyChecks` unless `--safety-checks` is passed).
    #[arg(long, default_value_t = false)]
    release: bool,

    /// AOT-compile the program via MLIR + LLVM to a standalone native executable at `PATH`.
    #[arg(short = 'o', long = "output", value_name = "PATH")]
    output: Option<String>,

    /// AOT-compile `@export` functions into a native shared library (`.dylib`/`.so`) at `PATH`.
    #[arg(long, value_name = "PATH")]
    emit_dylib: Option<String>,

    /// Emit a C11/C++ header file (`.h`/`.hpp`) declaring all `@export` functions and `@repr(c)` types.
    #[arg(long, value_name = "PATH")]
    emit_header: Option<String>,

    /// AOT-compile and write the native object file (`.o`) to `PATH`.
    #[arg(long, value_name = "PATH")]
    emit_obj: Option<String>,

    /// AOT-compile and write the optimized LLVM IR (`.ll`) to `PATH`.
    #[arg(long, value_name = "PATH")]
    emit_llvm: Option<String>,

    /// AOT-compile and write the target assembly (`.s`) to `PATH`.
    #[arg(long, value_name = "PATH")]
    emit_asm: Option<String>,

    /// Entry function name for AOT executable compilation (default: `main`).
    #[arg(long, value_name = "FUNCTION")]
    entry: Option<String>,

    /// Extra libraries to link when producing an AOT executable (`-l<LIB>`, repeatable).
    #[arg(short = 'l', long = "link", value_name = "LIB")]
    link_libs: Vec<String>,

    /// Extra raw arguments passed to the system linker when producing an AOT executable (repeatable).
    #[arg(long = "link-arg", value_name = "ARG", allow_hyphen_values = true)]
    link_args: Vec<String>,

    /// Enable runtime safety checks (`info().safetyChecks = true`, turning on `assert` even in `--release`).
    #[arg(long, default_value_t = false, conflicts_with = "no_safety_checks")]
    safety_checks: bool,

    /// Disable runtime safety checks (`info().safetyChecks = false`, stripping `assert` even in debug builds).
    #[arg(long, default_value_t = false, conflicts_with = "safety_checks")]
    no_safety_checks: bool,

    /// For a `.dk` program: which functions are proved unable to fail a check or break their `post`; `contracts` (the
    /// default) takes those with a `pre`, `post`, `invariant`, `decreases` or `increases`.
    #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "all", value_parser = ["contracts", "all", "off"])]
    verify: Option<String>,

    /// For a `.dk` program: what to do about an `assert` that cannot be shown to always hold (`ignore` by default).
    #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "warn", value_parser = ["ignore", "warn", "error"])]
    unproven: Option<String>,

    /// Print what the proofs took on trust.
    #[arg(long, default_value_t = false)]
    verify_report: bool,

    /// Delete the checks that cannot fail; `trap` keeps them and panics naming the prover if one ever does.
    #[arg(long, value_name = "MODE", num_args = 0..=1, require_equals = true, default_missing_value = "on", value_parser = ["on", "trap"])]
    check_elim: Option<String>,

    /// For a `.dk` program: the fast-math flags float code may use (`reassoc,nnan,ninf,nsz,arcp,contract,afn`; all of
    /// them with no value). `info().fastMath` says which are on.
    #[arg(long, value_name = "FLAGS", num_args = 0..=1, require_equals = true, default_missing_value = "fast")]
    fast_math: Option<String>,

    /// With `--run`: do not print what the program never freed.
    #[arg(long, default_value_t = false, requires = "run")]
    no_leak_report: bool,

    /// With `--run`: how a panic of the program is written. `full` (the default) is the report with the source it marks, then the stack; `short` is two lines,
    /// where it happened and the message. The exit status of a function that panicked is 101, whichever.
    #[arg(long, value_enum, default_value_t = PanicArg::Full, requires = "run")]
    panic: PanicArg,

    /// With `--run`: exit with an error when the program leaks memory or frees what it should not.
    #[arg(long, default_value_t = false, requires = "run")]
    fail_on_leaks: bool,

    /// With `--diff`: floats within N units in the last place count as equal.
    #[arg(long, value_name = "N", default_value_t = 0)]
    ulps: u64,

    /// With `--diff`: values (by name) that are not compared (handles, addresses).
    #[arg(long, value_name = "NAMES", value_delimiter = ',')]
    ignore: Vec<String>,

    /// For a `.dk` program: every other `.dk` file under DIR is part of its package (`build.dk`, `package.dk`, and the
    /// folders `build`, `tests` and `deps` are not).
    #[arg(long, value_name = "DIR")]
    sources: Option<std::path::PathBuf>,

    /// For a `.dk` program: a compile-time constant `core.build.define(str, "NAME")` reads. Repeat for several.
    #[arg(long = "define", value_name = "NAME=VALUE")]
    defines: Vec<String>,

    /// The target the IR is compiled for, `arch-vendor-os[-env]` (default: this machine).
    #[arg(long, value_name = "TRIPLE")]
    target: Option<String>,
}

/// What `--print-ir-before` / `--print-ir-after` ask for.
fn print_filter(names: &[String]) -> PrintFilter {
    if names.is_empty() {
        PrintFilter::None
    } else if names.iter().any(|n| n == "all") {
        PrintFilter::All
    } else {
        PrintFilter::Named(names.to_vec())
    }
}

/// The front end only reports phases; passes and the final report belong to the pass manager's
/// copy of the same hook, so a hook shared by both prints once.
struct PhasesOnly(Arc<dyn Instrumentation>);

impl Instrumentation for PhasesOnly {
    fn phase(&self, event: &PhaseEvent) {
        self.0.phase(event)
    }
}

fn finish_all(hooks: &[Arc<dyn Instrumentation>]) {
    for hook in hooks {
        hook.finish();
    }
}

/// The hooks the flags ask for.
fn hooks(args: &Args) -> Vec<Arc<dyn Instrumentation>> {
    let mut all: Vec<Arc<dyn Instrumentation>> = Vec::new();
    if args.timing {
        all.push(Arc::new(TimingHook::new()));
    }
    if args.stats {
        all.push(Arc::new(StatisticsHook::new()));
    }
    if let Some(path) = &args.trace_file {
        all.push(Arc::new(ChromeTraceHook::new(path)));
    }
    if !args.print_ir_before.is_empty() || !args.print_ir_after.is_empty() {
        all.push(Arc::new(
            IrPrintHook::new(
                print_filter(&args.print_ir_before),
                print_filter(&args.print_ir_after),
            )
            .only_if_changed(args.print_ir_after_change),
        ));
    }
    all
}

/// `--run`: the program's function in the VM, the debugger, or against the JIT.
#[cfg(feature = "run")]
fn run_function(args: &Args, function: &str) -> ! {
    use dark_lang_debugger::tool::{Job, Mode, PanicFormat, parse_value, run_with};
    let mode = if args.native {
        Mode::Native
    } else if args.diff {
        Mode::Diff
    } else if args.dap {
        Mode::Dap
    } else if args.debug {
        Mode::Debug
    } else {
        Mode::Run
    };
    let result = args
        .run_args
        .iter()
        .map(|a| parse_value(a))
        .collect::<Result<Vec<_>, _>>()
        .map_err(dark_lang_debugger::tool::Failure::Error)
        .and_then(|values| {
            let format = match args.panic {
                PanicArg::Full => PanicFormat::Full,
                PanicArg::Short => PanicFormat::Short,
            };
            run_with(
                Job {
                    optimized: false,
                    file: args.input.clone(),
                    imports: args.imports.clone(),
                    function: function.to_owned(),
                    args: values,
                    mode,
                    level: args.opt,
                    ulps: args.ulps,
                    ignore: args.ignore.clone(),
                    tier: !args.no_jit,
                    eager: args.jit_eager,
                    memory: dark_lang_debugger::tool::MemoryMode {
                        check: args.check_memory,
                        report: !args.no_leak_report,
                        fail_on_leaks: args.fail_on_leaks,
                        accounting: args
                            .accounting
                            .unwrap_or(if args.release {
                                AccountingArg::Off
                            } else {
                                AccountingArg::Full
                            })
                            .into(),
                    },
                },
                format,
            )
        });
    match result {
        Ok(()) => std::process::exit(0),
        // a function that panicked has its own status (101, as Rust's); a job that could not run is 1
        Err(failure) => {
            eprintln!("{}", failure.message());
            std::process::exit(failure.exit_code())
        }
    }
}

fn precompile_metallib(msl: &str) -> Option<Vec<u8>> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tag = format!("{}_{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed));
    let air = std::env::temp_dir().join(format!("dark_gpu_{tag}.air"));
    let lib = std::env::temp_dir().join(format!("dark_gpu_{tag}.metallib"));

    let mut child = Command::new("xcrun")
        .args(["metal", "-x", "metal", "-O2", "-c", "-", "-o"])
        .arg(&air)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(msl.as_bytes());
    }
    let ok_air = child.wait().ok().is_some_and(|s| s.success());
    if !ok_air {
        let _ = std::fs::remove_file(&air);
        return None;
    }
    let ok_lib = Command::new("xcrun")
        .args(["metallib"])
        .arg(&air)
        .arg("-o")
        .arg(&lib)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()
        .is_some_and(|s| s.success());
    let _ = std::fs::remove_file(&air);
    let bytes = if ok_lib { std::fs::read(&lib).ok() } else { None };
    let _ = std::fs::remove_file(&lib);
    bytes
}

/// The Metal (and, when asked for, PTX, GCN and WGSL) writers every native build of a `gpu.launch` goes through, whether it
/// is a single file or a package.
fn install_gpu_emitters() {
    dark_lang_dil::parser::passes::install_msl_emitter(|ctx, module, op, target| {
        let s = match dark_lang_gpu_metal::msl::emit_aot(ctx, module, op, target) {
            Ok(s) => s,
            Err(e) => {
                if std::env::var("DARK_GPU_DEBUG").is_ok_and(|lvl| lvl == "2") {
                    let mut buf = String::new();
                    let mut w = dark_lang_dil::parser::ir::dumper::Writer::new(&mut buf);
                    let _ = w.write_op(ctx, module, op);
                    eprintln!("{buf}");
                }
                return Err(e);
            }
        };
        let extra = std::env::var("DARK_GPU_AOT_TARGETS").unwrap_or_default();
        let want_ptx = extra.contains("ptx") || extra.contains("all") || !cfg!(target_os = "macos");
        let want_gcn = extra.contains("gcn") || extra.contains("all");
        let want_wgsl = extra.contains("wgsl") || extra.contains("all");
        let ptx = if want_ptx {
            "nvptx64-nvidia-cuda"
                .parse::<dark_lang_features::target::TargetSpec>()
                .ok()
                .and_then(|t| dark_lang_gpu_native::compile_aot(ctx, module, op, &t).ok())
                .map(|c| c.assembly)
        } else {
            None
        };
        let gcn = if want_gcn {
            "amdgcn-amd-amdhsa"
                .parse::<dark_lang_features::target::TargetSpec>()
                .ok()
                .and_then(|t| dark_lang_gpu_native::compile_aot(ctx, module, op, &t).ok())
                .map(|c| c.assembly)
        } else {
            None
        };
        let wgsl = if want_wgsl {
            match dark_lang_webgpu::wgsl::emit_aot(ctx, module, op, target) {
                Ok(w) => Some(w.source),
                Err(e) => {
                    if std::env::var_os("DARK_GPU_DEBUG").is_some() {
                        eprintln!("[gpu-aot] WGSL emit failed: {e}");
                    }
                    None
                }
            }
        } else {
            None
        };
        let msl_binary = if cfg!(target_os = "macos")
            && std::env::var("DARK_GPU_METALLIB").as_deref() == Ok("1")
        {
            precompile_metallib(&s.source)
        } else {
            None
        };
        Ok(dark_lang_dil::parser::passes::AotMslArtifact {
            source: s.source,
            msl_binary,
            ptx,
            gcn,
            wgsl,
            param_values: s.param_values,
            param_sources: Vec::new(),
            buffers: s.buffers,
            written: s.written,
        })
    });
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some(dark_lang_dil::vm::isolate::WORKER_ARG) {
        #[cfg(feature = "run")]
        dark_lang_dil::vm::isolate::run_worker_with(dark_lang_debugger::tool::configure_isolated_vm);
        #[cfg(not(feature = "run"))]
        dark_lang_dil::vm::isolate::run_worker();
        return;
    }
    install_gpu_emitters();
    let words: Vec<String> = std::env::args().skip(1).collect();
    // (before anything here starts a thread: the worker forks itself for each test)
    if words.first().map(String::as_str) == Some(dark_lang_driver::TEST_WORKER_ARG) {
        dark_lang_driver::run_test_worker(&words[1..]);
        return;
    }
    if words.is_empty() || matches!(words.first().map(String::as_str), Some("-h" | "--help" | "help")) {
        // When inside (or pointed at) a project with a `build.dk`, delegate to `build.dk` so
        // `dark --help` lists the actual registered plugins and custom commands.
        let help_args = if words.is_empty() { &[][..] } else { &words[1..] };
        let target_dir = help_args
            .first()
            .filter(|a| !a.starts_with('-') && Path::new(a).is_dir())
            .map(Path::new)
            .unwrap_or_else(|| Path::new("."));
        if target_dir.join("build.dk").is_file() {
            let lib_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
            match dark_lang_driver::project("help", help_args, lib_dir) {
                Ok(status) => std::process::exit(status),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        println!(
            "Usage: dark <COMMAND> [OPTIONS]\n\
             \n\
             Project commands (handled by build.dk / std.build):\n\
             \x20 build [TARGET]    Compile project artifacts\n\
             \x20 run [TARGET]      Build and run an executable (`-- <args>` to forward)\n\
             \x20 check [TARGET]    Typecheck without emitting binaries or running project code\n\
             \x20 doc [OPTIONS]     Build the API docs, guide and tutorial and open them (outside a project, or\n\
             \x20                   with `--std`: the standard library's; `--no-open` to only write them)\n\
             \x20 fmt [OPTIONS]     Format Dark source files (`--check`, `--diff`, `--stdout`)\n\
             \x20 debug [TARGET]    Debug a project interactively or over DAP (`--dap`)\n\
             \x20 test [OPTIONS]    Run project tests\n\
             \x20 <custom>          Any custom command defined in build.dk\n\
             \n\
             Direct toolchain commands:\n\
             \x20 new <NAME>        Create a new Dark project (`--lib` for a library package)\n\
             \x20 init [DIR]        Initialize a Dark project in an existing directory (`--lib` for a library)\n\
             \x20 add <NAME>        Add a dependency to build.dk or pkg.dk (`--path`, `--git`, `--version`)\n\
             \x20 publish           Publish the current package to a registry (`--registry`, `--version`)\n\
             \x20 <file.dk>         Compile, check, or run a single Dark source file\n\
             \x20 dil <file.dil>    Low-level DIL IR compiler, pass runner, and VM\n\
             \n\
             Run `dark <command> --help` for command-specific options."
        );
        return;
    }

    // Scaffolding & registry commands handled directly without requiring an existing `build.dk`.
    if let Some(first @ ("new" | "init" | "add" | "publish")) = words.first().map(String::as_str) {
        let rest = &words[1..];
        let res = match first {
            "new" => dark_lang_driver::cmd_new(rest),
            "init" => dark_lang_driver::cmd_init(rest),
            "add" => dark_lang_driver::cmd_add(rest),
            "publish" => dark_lang_driver::cmd_publish(rest),
            _ => unreachable!(),
        };
        if let Err(e) = res {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let mut args = if words.first().map(String::as_str) == Some("dil") {
        let dil_argv = std::iter::once("dark dil".to_owned()).chain(words.into_iter().skip(1));
        Args::parse_from(dil_argv)
    } else if let Some(first) = words.first().map(String::as_str) {
        let is_flag = first.starts_with('-');
        let is_source_file = first.ends_with(".dk") || first.ends_with(".dil") || Path::new(first).is_file();
        let is_reserved_builtin = matches!(first, "audit");
        if !is_flag && !is_source_file && !is_reserved_builtin {
            let lib_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
            match dark_lang_driver::project(first, &words[1..], lib_dir) {
                Ok(status) => std::process::exit(status),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        if is_reserved_builtin {
            eprintln!("error: `dark {first}` is not implemented yet");
            std::process::exit(1);
        }
        Args::parse()
    } else {
        Args::parse()
    };
    if args.debug && args.run.is_none() && args.input.ends_with(".dk") {
        args.run = Some("main".to_owned());
    }
    if args.input.ends_with(".dk") {
        // Direct `dark file.dk --test` delegates to `dark_lang_driver` so compilation and reporting run in-process via `std.build`.
        if args.test {
            let lib_dir = args
                .lib_dir
                .clone()
                .or_else(|| std::env::var("DARK_LIB_DIR").ok())
                .unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib").to_owned());
            let mut words = vec![args.input.clone()];
            if args.release {
                words.push("--release".to_owned());
            }
            if args.skip_slow {
                words.push("--skip-slow".to_owned());
            }
            if let Some(ref f) = args.test_filter {
                words.push(f.clone());
            }
            for d in &args.defines {
                words.push("-D".to_owned());
                words.push(d.clone());
            }
            for l in &args.link_libs {
                words.push("-l".to_owned());
                words.push(l.clone());
            }
            match dark_lang_driver::project("test", &words, &lib_dir) {
                Ok(code) => std::process::exit(code),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        run_frontend(&args);
        return;
    }
    if let Some(gpu) = &args.gpu {
        // SAFETY: before anything else runs, so no other thread reads the environment
        unsafe { std::env::set_var("DIL_GPU", gpu) };
    }
    if let Some(function) = &args.run {
        #[cfg(feature = "run")]
        run_function(&args, function);
        #[cfg(not(feature = "run"))]
        {
            let _ = function;
            eprintln!("this `dark` was built without the `run` feature");
            std::process::exit(1);
        }
    }

    let ctx = Arc::new(Context::new());
    let store = ctx.value_store().clone();
    let consumer: Arc<dyn Consumer> = StreamConsumer::stderr(ColorChoice::Auto);

    let source = Arc::new(
        SourceManager::from_file(Path::new(&args.input), consumer.clone())
            .unwrap_or_else(|| std::process::exit(1)),
    );

    let codes = dark_lang_diagnostics::code_registry();
    let cfg = ParallelConfig {
        threads: args.threads,
        // `--threads 1` means one: a pool of one is not worth building
        min_tokens: if args.threads == 1 {
            usize::MAX
        } else {
            ParallelConfig::default().min_tokens
        },
        min_bytes: if args.threads == 1 {
            usize::MAX
        } else {
            ParallelConfig::default().min_bytes
        },
        ..ParallelConfig::default()
    };
    let hooks = hooks(&args);
    let mut instr = Instrument::new(args.trace);
    for hook in &hooks {
        instr = instr.with_hook(PhasesOnly(hook.clone()));
    }

    let mut hooks_finished = false;

    // 1. Lex.
    let buf = instr.phase(
        "lex",
        || lex_with(store, source, consumer.clone(), codes.clone(), &cfg),
        |buf| vec![("tokens", buf.size() as u64)],
    );
    if buf.has_error() {
        finish_all(&hooks);
        std::process::exit(1);
    }

    // 2. Parse: tokens → flat events → CST. Recovery keeps the tree complete on errors, so
    //    the CST is always printable. Emitter locations ARE token indices
    //    (TokenDiagnosticConverter); a bump arena backs transient parse strings.
    let bump = dark_lang_adt::sync_bump::SyncBump::new();

    let out = instr.phase(
        "cst",
        || parse_cst_with(ctx.clone(), &buf, &consumer, codes.clone(), &bump, &cfg),
        |out| vec![("nodes", out.cst.nodes.len() as u64)],
    );

    // CST → IR lowering is not wired up in the new parser yet, so the CST is the output.
    if args.dump_cst {
        println!("{}", out.cst.display(&buf));
    }

    // 3. Convert: CST → IR (aliases expanded, types and attributes interned, SSA resolved).
    let mut has_error = out.has_error;
    if !has_error {
        let mut converted = instr.phase(
            "ir",
            || {
                convert_with(
                    &ctx,
                    Arc::new(buf),
                    &out.cst,
                    out.registry,
                    &consumer,
                    codes.clone(),
                    &cfg,
                )
            },
            |c| vec![("ops", c.module.ops.len() as u64)],
        );
        has_error = converted.has_error;

        // the modules the program imports join it before anything checks it
        if !has_error {
            for import in &args.imports {
                if let Err(message) = dark_lang_dil::parser::ir::dilm::import_module(&ctx, &mut converted.module, import) {
                    eprintln!("error: --import {import}: {message}");
                    has_error = true;
                    break;
                }
            }
        }

        // 4. Passes: the pipeline from `--pipeline`, with every hook watching. The manager
        //    finishes the hooks when it is done, so they are finished here only if it did not run.
        let mut passes_ran = false;
        if !has_error {
            let lowered = format!("{STANDARD}, {LOWER}");
            let standard = if args.lower {
                lowered.as_str()
            } else {
                STANDARD
            };
            let with_facts = format!("{standard}, export-facts");
            let standard = if args.export_facts && !args.lower {
                with_facts.as_str()
            } else {
                standard
            };
            if let Some(text) = args.pipeline.as_deref().or(args.check.then_some(standard)) {
                let mut registry = PassRegistry::new();
                register_standard(&mut registry);
                let unspecialized = args
                    .no_specialize
                    .then(|| text.replace("specialize, simplify-instances, ", ""));
                let text = unspecialized.as_deref().unwrap_or(text);
                let erasing = args
                    .erase_generics
                    .then(|| text.replace("specialize", "specialize, erase-generics"));
                let text = erasing.as_deref().unwrap_or(text);
                let mut pipeline = Pipeline::parse(text, &registry).unwrap_or_else(|error| {
                    eprintln!("error: {error}");
                    std::process::exit(2);
                });
                if args.verify_each {
                    pipeline
                        .verify_each(&|| Box::new(dark_lang_dil::parser::verify::TypeVerifyPass));
                }
                // the target, with its core and features; without `--target`, this machine, probed
                converted.module.target = match &args.target {
                    Some(target) => target.parse().unwrap_or_else(|error| {
                        eprintln!("error: {error}");
                        std::process::exit(2);
                    }),
                    None => dark_lang_features::target::TargetSpec::host(true),
                };
                let mut manager = PassManager::new();
                manager
                    .set_pipeline(pipeline)
                    .threads(args.threads)
                    .keep_going(args.keep_going);
                for hook in &hooks {
                    manager.instrument(hook.clone());
                }
                has_error = manager
                    .run(&ctx, &mut converted.module, &consumer, &codes)
                    .is_err();
                passes_ran = true;
            }
        }
        hooks_finished = passes_ran;

        if let (Some(path), false) = (&args.emit_dilm, has_error) {
            // a unit that imports a declaration judges its threads by what is written here
            let mut registry = PassRegistry::new();
            register_standard(&mut registry);
            let mut summary = PassManager::new();
            summary.set_pipeline(Pipeline::parse("region-summary", &registry).expect("a known pipeline"));
            has_error = summary.run(&ctx, &mut converted.module, &consumer, &codes).is_err();
            match dark_lang_dil::parser::ir::dilm::write(&ctx, &converted.module) {
                Ok(bytes) => {
                    if let Err(error) = std::fs::write(path, bytes) {
                        eprintln!("error: {path}: {error}");
                        has_error = true;
                    }
                }
                Err(error) => {
                    eprintln!("error: --emit-dilm {path}: {error}");
                    has_error = true;
                }
            }
        }

        if args.dump_ir && !has_error {
            dark_lang_dil::parser::passes::number_made_names(&mut converted.module);
            let mut text = String::new();
            Writer::new(&mut text)
                .write_module(&ctx, &converted.module)
                .expect("writing to a String cannot fail");
            print!("{text}");
        }
        // the process ends next: freeing a module of millions of ops one by one is time for nothing
        std::mem::forget(converted);
    }

    // the pass manager finishes the hooks when it runs; otherwise they are finished here
    if !hooks_finished {
        finish_all(&hooks);
    }
    instr.report();
    std::process::exit(has_error as i32);
}

/// Whether the function `name` of `text` is written in a form that only `std.start` can run: it takes an `Init` or
/// `[]str`, or returns an error (`T ! E`, `Result(T, E)`). Read from its signature line: a program's own `main` that takes
/// numbers, and what it returns, are run as they are.
fn takes_start_form(text: &str, name: &str) -> bool {
    let Some(line) = text.lines().find(|line| {
        line.strip_prefix(name)
            .map(str::trim_start)
            .and_then(|rest| rest.strip_prefix("::"))
            .is_some_and(|rest| rest.trim_start().starts_with("fn"))
    }) else {
        return false;
    };
    let (params, result) = line.split_once("->").map_or((line, ""), |(p, r)| (p, r));
    // the result ends where the body begins
    let result = result.split(['{']).next().unwrap_or("");
    let result = result.split(" =").next().unwrap_or("");
    params.contains(": Init") || params.contains(": []str") || params.contains(": Slice(str)") || result.contains(" ! ") || result.contains("Result(")
}

/// Whether `text` declares a global and its `name` returns nothing: run through `std.start`, which drops what the globals
/// own once it has returned. A `name` that returns a value is run as it is, so that the value is shown.
fn leaves_globals(text: &str, name: &str) -> bool {
    let returns_nothing = text.lines().any(|line| {
        line.strip_prefix(name)
            .map(str::trim_start)
            .and_then(|rest| rest.strip_prefix("::"))
            .is_some_and(|rest| rest.trim_start().starts_with("fn()") && !rest.contains("->"))
    });
    returns_nothing
        && text.lines().any(|line| {
            let after = line.trim_start_matches(|c: char| c.is_alphanumeric() || c == '_');
            let declared = after.len() < line.len() && line.starts_with(|c: char| c.is_alphabetic() || c == '_');
            let after = after.trim_start();
            declared && (after.starts_with(":=") || (after.starts_with(':') && !after.starts_with("::") && after.contains('=')))
        })
}

/// The `.dk` files of the package in `dir` but `entry`, each with its path inside `dir` (which names its module).
fn package_files(dir: &Path, entry: &Path) -> std::io::Result<Vec<(String, String)>> {
    let entry = std::fs::canonicalize(entry)?;
    let mut found = Vec::new();
    let mut pending = vec![(dir.to_path_buf(), String::new())];
    while let Some((folder, prefix)) = pending.pop() {
        for item in std::fs::read_dir(&folder)? {
            let at = item?.path();
            let Some(name) = at.file_name().and_then(|n| n.to_str()).map(str::to_owned) else { continue };
            if at.is_dir() {
                if !name.starts_with('.') && !matches!(name.as_str(), "build" | "tests" | "deps") {
                    pending.push((at, format!("{prefix}{name}/")));
                }
            } else if name.ends_with(".dk")
                && !(prefix.is_empty() && matches!(name.as_str(), "build.dk" | "package.dk"))
                && std::fs::canonicalize(&at)? != entry
            {
                found.push((format!("{prefix}{name}"), std::fs::read_to_string(&at)?));
            }
        }
    }
    found.sort();
    Ok(found)
}

/// `s` as the text of a Dark string literal.
fn dark_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Whether `text` declares the function `name` at the top level (`name :: fn`).
fn declares_entry(text: &str, name: &str) -> bool {
    text.lines().any(|line| {
        line.strip_prefix(name)
            .map(str::trim_start)
            .and_then(|rest| rest.strip_prefix("::"))
            .is_some_and(|rest| rest.trim_start().starts_with("fn"))
    })
}

/// A `.dk` program through the front end: the libraries the workspace asks for (loaded from `--lib-dir` or
/// `DARK_LIB_DIR`; nothing is built in), then the program, parsed, declared, and its functions' bodies checked (the libraries' too with `--check-lib`). `--dump-cst`
/// prints its tree.
fn run_frontend(args: &Args) {
    use dark_lang_diagnostics::consumer::ErrorTrackingConsumer;
    use dark_lang_frontend::sched::Outcome;
    use dark_lang_frontend::session::Frontend;
    use dark_lang_frontend::ids::EntityId;
    use dark_lang_frontend::units::entity::EntityKind;
    use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
    use dark_lang_frontend::workspace::{BuildConfig, BuildMode, OptLevel, Workspace};

    let timing = std::env::var_os("DARK_TIMING").is_some();
    let t_start = std::time::Instant::now();
    let consumer = Arc::new(ErrorTrackingConsumer::new(StreamConsumer::stderr(ColorChoice::Auto)));
    let mut fe = Frontend::new(consumer.clone());
    if let Some(mode) = &args.verify {
        use dark_lang_frontend::workspace::{set_verify, Verify};
        set_verify(match mode.as_str() {
            "all" => Verify::All,
            "off" => Verify::Off,
            _ => Verify::Contracts,
        });
    }
    if let Some(mode) = &args.unproven {
        use dark_lang_frontend::workspace::{set_unproven, Unproven};
        set_unproven(match mode.as_str() {
            "warn" => Unproven::Warn,
            "error" => Unproven::Error,
            _ => Unproven::Ignore,
        });
    }
    if args.verify_report {
        dark_lang_frontend::workspace::enable_verify_report();
    }
    if let Some(mode) = &args.check_elim {
        dark_lang_frontend::workspace::enable_check_elim(mode == "trap");
    }
    let mut build = BuildConfig::host();
    if let Some(spec) = &args.target {
        let parsed: dark_lang_features::target::TargetSpec = spec.parse().unwrap_or_else(|e| {
            eprintln!("error: {e}");
            std::process::exit(1);
        });
        build.link_libc = BuildConfig::default_link_libc(&parsed);
        build.target = parsed;
    }
    if args.test {
        build.mode = BuildMode::Test;
        // Safety checks are always on in a test run, even in `--release`.
        build.safety_checks = true;
    } else if args.release {
        build.mode = BuildMode::Release;
        build.opt = OptLevel::Speed;
        build.safety_checks = BuildConfig::default_safety_checks(BuildMode::Release);
    }
    if !args.test {
        if args.safety_checks {
            build.safety_checks = true;
        } else if args.no_safety_checks {
            build.safety_checks = false;
        }
    }
    if let Some(flags) = &args.fast_math {
        build.fast_math = dark_lang_dil::parser::dialects::arith::fastmath::parse(flags).unwrap_or_else(|e| {
            eprintln!("error: --fast-math: {e}");
            std::process::exit(1);
        });
    }
    fe.set_build_config(build);
    for define in &args.defines {
        let Some((name, value)) = define.split_once('=') else {
            eprintln!("error: --define takes NAME=VALUE, not `{define}`");
            std::process::exit(1);
        };
        fe.define(name, dark_lang_frontend::comptime::value::CtValue::Bytes(value.as_bytes().into()));
    }
    // checking only reads; running or writing a program builds what it imports and lets its `#run`s call C
    if args.test
        || args.run.is_some()
        || args.output.is_some()
        || args.emit_dylib.is_some()
        || args.emit_obj.is_some()
        || args.emit_asm.is_some()
        || args.emit_llvm.is_some()
    {
        fe.allow_project_code();
    }
    let mut files = Vec::new();
    let lib_dir = args
        .lib_dir
        .clone()
        .or_else(|| std::env::var("DARK_LIB_DIR").ok())
        .or_else(|| {
            let candidate = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib"));
            candidate.is_dir().then(|| candidate.to_string_lossy().into_owned())
        });
    let require_lib_dir = || -> &str {
        match &lib_dir {
            Some(dir) => dir.as_str(),
            None => {
                eprintln!("error: no library folder: pass `--lib-dir DIR` or set `DARK_LIB_DIR` (or `--lib none`)");
                std::process::exit(1);
            }
        }
    };
    let workspace = match args.lib {
        LibArg::Std => {
            let dir = require_lib_dir();
            let std = fe.add_package("std");
            match fe.add_dir(std, &Path::new(dir).join("std")) {
                Ok(added) => files.extend(added),
                Err(e) => {
                    eprintln!("error: can't read the library `std` in {dir}: {e}");
                    std::process::exit(1);
                }
            }
            Workspace::std(std)
        }
        LibArg::Core => {
            let dir = require_lib_dir();
            let std = fe.add_package("std");
            match fe.add_dir_under(std, "core", &Path::new(dir).join("std").join("core")) {
                Ok(added) => files.extend(added),
                Err(e) => {
                    eprintln!("error: can't read the library `std.core` in {dir}: {e}");
                    std::process::exit(1);
                }
            }
            Workspace::core(std)
        }
        LibArg::None => Workspace::bare(),
    };
    fe.set_workspace(workspace);

    let path = Path::new(&args.input);
    let mut text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("error: can't read {}: {e}", args.input);
        std::process::exit(1);
    });
    // an executable is entered through `std.start`, which reads what the `main` asks for (`fn(init: Init)`, a returned
    // error) and turns what it gives back into the exit status: one line after the program says so
    let starts = args.output.is_some()
        && args.emit_dylib.is_none()
        && matches!(args.lib, LibArg::Std)
        && declares_entry(&text, args.entry.as_deref().unwrap_or("main"));
    if starts {
        let entry = args.entry.as_deref().unwrap_or("main");
        text.push_str(&format!(
            "\nuse std.start.{{ startProgram }}\n__start :: fn(argc: i32, argv: u64) -> i32 = startProgram({entry}, argc, argv)\n"
        ));
    }
    // the same for `--run` of a `main` in a form that needs it: the VM has no C `main`, so the arguments are the program's
    // name and the `--arg`s, as strings
    let run_starts = !starts
        && args.output.is_none()
        && matches!(args.lib, LibArg::Std)
        && args.run.as_deref().is_some_and(|f| takes_start_form(&text, f) || leaves_globals(&text, f));
    if run_starts {
        let entry = args.run.as_deref().unwrap_or("main");
        let mut words = vec![dark_string(&args.input)];
        words.extend(args.run_args.iter().map(|a| dark_string(a)));
        text.push_str(&format!(
            "\nuse std.start.{{ startWith }}\n__start :: fn() -> i32 = startWith({entry}, [{}])\n",
            words.join(", ")
        ));
    }
    let app = fe.add_package("app");
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && parent.exists()
    {
        dark_lang_clang_import::add_default_search_dir(parent);
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or(&args.input);
    let program = fe.add_file(app, name, text.clone());
    files.push(program);
    if let Some(dir) = &args.sources {
        match package_files(dir, path) {
            Ok(others) => files.extend(others.into_iter().map(|(name, text)| fe.add_file(app, &name, text))),
            Err(e) => {
                eprintln!("error: can't read the package in {}: {e}", dir.display());
                std::process::exit(1);
            }
        }
    }

    let t_loaded = std::time::Instant::now();
    let keys: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    if let Outcome::Stuck(report) = fe.run(&keys) {
        eprintln!("error: the build is stuck: {report:?}");
        std::process::exit(1);
    }
    let t_imported = std::time::Instant::now();
    if timing {
        eprintln!(
            "[timing] frontend: load_files={:.1}ms parse+declare+import={:.1}ms (files={})",
            (t_loaded - t_start).as_secs_f64() * 1000.0,
            (t_imported - t_loaded).as_secs_f64() * 1000.0,
            files.len(),
        );
    }
    if args.check_docs {
        fe.session.report_file_docs(program);
    }
    if let Some(out_dir) = &args.doc_out {
        let fmt = match args.doc_format {
            DocFormatArg::Html => dark_lang_frontend::doc::DocFormat::Html,
            DocFormatArg::Md => dark_lang_frontend::doc::DocFormat::Markdown,
            DocFormatArg::Json => dark_lang_frontend::doc::DocFormat::Json,
        };
        let doc_files: Vec<_> = if args.check_lib {
            if text.trim().is_empty() {
                files.iter().copied().filter(|&f| f != program).collect()
            } else {
                files.clone()
            }
        } else {
            vec![program]
        };
        match dark_lang_frontend::doc::write_docs(&fe.session, &doc_files, Path::new(out_dir), fmt) {
            Ok(written) => {
                println!("wrote {} doc file(s) to {out_dir}", written.len());
                if fmt == dark_lang_frontend::doc::DocFormat::Html && !args.no_open {
                    dark_lang_driver::open_in_browser(&Path::new(out_dir).join("index.html"));
                }
                return;
            }
            Err(e) => {
                eprintln!("error: failed to write docs to {out_dir}: {e}");
                std::process::exit(1);
            }
        }
    }
    if args.doctest {
        let opts = dark_lang_frontend::doc::DoctestOptions {
            worker_exe: std::env::current_exe().ok(),
            filter: args.doctest_filter.clone(),
            ..Default::default()
        };
        let summary = dark_lang_frontend::doc::run_doctests(
            &[("app", &[(name, text.as_str())])],
            &opts,
        );
        for res in &summary.results {
            match &res.status {
                dark_lang_frontend::doc::DoctestStatus::Passed => {
                    let mode = if res.isolated_subprocess { " [isolated]" } else { "" };
                    println!("doctest {} ... ok{mode}", res.name);
                }
                dark_lang_frontend::doc::DoctestStatus::Ignored => {
                    println!("doctest {} ... ignored", res.name);
                }
                dark_lang_frontend::doc::DoctestStatus::Failed(why) => {
                    eprintln!("doctest {} ... FAILED\n{why}", res.name);
                }
            }
        }
        println!(
            "\ndoctest result: {}. {} passed; {} failed; {} ignored",
            if summary.all_passed() { "ok" } else { "FAILED" },
            summary.passed,
            summary.failed,
            summary.ignored
        );
        if !summary.all_passed() {
            std::process::exit(1);
        }
        return;
    }
    if args.dump_cst {
        let sources = &fe.session.sources;
        println!("{}", sources.tree(program).dump(sources.lexed(program)));
    }
    // Validate type declarations (`: Copy`, `: ~Copy`, `: Pinned`, `: Pod`, `: Zst`, `: Sized`, etc.)
    if args.check_lib {
        let mut check_files = files.clone();
        if !check_files.contains(&program) {
            check_files.push(program);
        }
        fe.check_type_decls(&check_files);
    } else {
        fe.check_type_decls(&[program]);
    }
    // the program's functions' bodies checked, and with `--check-lib` the libraries'
    let bodies: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            (entity.file == program || (args.check_lib && files.contains(&entity.file)))
                && matches!(entity.kind, EntityKind::Function(_) | EntityKind::Extension)
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    if let Outcome::Stuck(report) = fe.run(&bodies) {
        eprintln!("error: the build is stuck: {report:?}");
        std::process::exit(1);
    }
    // the program's top-level `#run`s execute while it compiles, one at a time so their effects keep source order
    for run in fe.top_level_runs(program) {
        if consumer.seen_error() {
            break;
        }
        let key = fe.key(UnitId::Entity(run), EntityStage::Runnable);
        if let Outcome::Stuck(report) = fe.run(&[key]) {
            eprintln!("error: the build is stuck: {report:?}");
            std::process::exit(1);
        }
    }
    if let Err(e) = fe.write_expansion_file() {
        eprintln!("warning: failed to write expansion file: {e}");
    }
    if consumer.seen_error() {
        if args.dump_expansions && !fe.expansion_source().is_empty() {
            println!("{}", fe.expansion_source());
        }
        std::process::exit(1);
    }
    let wants_aot = args.output.is_some()
        || args.emit_dylib.is_some()
        || args.emit_header.is_some()
        || args.emit_obj.is_some()
        || args.emit_llvm.is_some()
        || args.emit_asm.is_some();

    let proofs = dark_lang_frontend::lower::proof_roots(&fe, &files);
    // a check that builds nothing still proves what it is asked to
    if !wants_aot
        && args.run.is_none()
        && let Err(e) = dark_lang_frontend::lower::prove(&mut fe, program, &files)
    {
        eprintln!("error: {e}");
        std::process::exit(1);
    }

    // a check that builds nothing still looks for uses of the context where there is none
    if !wants_aot
        && args.run.is_none()
        && let Err(e) = dark_lang_frontend::lower::check_context_use(&mut fe, program)
    {
        eprintln!("error: {e}");
        std::process::exit(1);
    }

    if wants_aot {
        #[cfg(not(feature = "run"))]
        {
            eprintln!("error: AOT compilation requires the `run` (LLVM/MLIR) feature");
            std::process::exit(1);
        }
        #[cfg(feature = "run")]
        {
            use dark_lang_frontend::types::header::Header;
            use dark_lang_mlir::aot::{AotOptions, EntryReturn, compile_aot};
            use dark_lang_mlir::frontend::Program;

            let entry_name = if starts { "__start" } else { args.entry.as_deref().unwrap_or("main") };
            let mut roots: Vec<EntityId> = Vec::new();
            let mut entry_entity: Option<EntityId> = None;

            for i in 0..fe.session.entities.len() {
                let e = EntityId::new(i as i32);
                let entity = fe.session.entities.get(e);
                if entity.file != program || !matches!(entity.kind, EntityKind::Function(_)) {
                    continue;
                }
                let is_entry = entity
                    .name
                    .is_some_and(|n| fe.session.stores.identifiers().get(n) == entry_name);
                let is_exported = matches!(
                    fe.session.entities.header(e),
                    Some(Header::Function(h)) if h.export.is_some()
                );
                if is_entry {
                    entry_entity = Some(e);
                }
                if is_entry || is_exported {
                    roots.push(e);
                }
            }
            if roots.is_empty() {
                eprintln!("error: the program has no `{entry_name}` or `@export` function to compile");
                std::process::exit(1);
            }
            roots.extend(proofs.iter().filter(|p| !roots.contains(p)).copied().collect::<Vec<_>>());
            let mut lowered = match dark_lang_frontend::lower::lower(&mut fe, &roots) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            };
            let target_spec: Option<dark_lang_features::target::TargetSpec> =
                args.target.as_deref().map(|t| match t.parse() {
                    Ok(spec) => spec,
                    Err(e) => {
                        eprintln!("error: invalid --target `{t}`: {e}");
                        std::process::exit(1);
                    }
                });
            if let Some(ref spec) = target_spec {
                lowered.built.module.target = spec.clone();
            }
            if let Err(e) = fe.write_expansion_file() {
                eprintln!("warning: failed to write expansion file: {e}");
            }
            if args.dump_expansions && !fe.expansion_source().is_empty() {
                println!("{}", fe.expansion_source());
            }
            if consumer.seen_error() {
                std::process::exit(1);
            }
            if args.dump_ir {
                dark_lang_dil::parser::passes::number_made_names(&mut lowered.built.module);
                println!("{}", lowered.built.text());
            }

            let entry_symbol = entry_entity.and_then(|ent| {
                lowered
                    .roots
                    .iter()
                    .find(|(e, _)| *e == ent)
                    .map(|(_, sym)| sym.clone())
            });
            let entry_return = entry_entity
                .and_then(|ent| match fe.session.entities.header(ent) {
                    Some(Header::Function(h)) => h.result.map(|r| match fe.session.types.get(r) {
                        dark_lang_frontend::types::ty::Type::Unit => EntryReturn::Void,
                        dark_lang_frontend::types::ty::Type::Int { bits: 32, .. } => EntryReturn::I32,
                        _ => EntryReturn::I64,
                    }),
                    _ => None,
                })
                .unwrap_or(EntryReturn::Void);
            let entry_return = if starts { EntryReturn::Start } else { entry_return };

            if let Some(ref hdr_path) = args.emit_header {
                let hdr = generate_c_export_header(&fe, program, &roots);
                if let Err(e) = std::fs::write(hdr_path, hdr) {
                    eprintln!("error: failed to write C header `{hdr_path}`: {e}");
                    std::process::exit(1);
                }
            }

            let needs_native_codegen = args.output.is_some()
                || args.emit_dylib.is_some()
                || args.emit_obj.is_some()
                || args.emit_llvm.is_some()
                || args.emit_asm.is_some();
            if !needs_native_codegen {
                return;
            }

            let level = if args.release { args.opt.max(3) } else { args.opt };
            let aot_opts = AotOptions {
                opt_level: level,
                target: target_spec,
                emit_llvm: args.emit_llvm.as_ref().map(Into::into),
                emit_asm: args.emit_asm.as_ref().map(Into::into),
                emit_obj: args.emit_obj.as_ref().map(Into::into),
                output: args.output.as_ref().map(Into::into),
                emit_dylib: args.emit_dylib.as_ref().map(Into::into),
                entry_symbol,
                entry_return,
                link_libs: args.link_libs.clone(),
                link_args: args.link_args.clone(),
                ..AotOptions::default()
            };
            let program_ir = Program::Built(lowered.built);
            if let Err(e) = compile_aot(&program_ir, &aot_opts) {
                eprintln!("error: AOT compilation failed:\n{e}");
                std::process::exit(1);
            }
            return;
        }
    }

    // `--run f`: the program lowered to DIL (as IR, through the builder) and `f` run on the VM
    if let Some(function) = &args.run {
        let function = &if run_starts { "__start".to_owned() } else { function.clone() };
        let Some(main) = (0..fe.session.entities.len()).map(|i| EntityId::new(i as i32)).find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == program
                && matches!(entity.kind, EntityKind::Function(_) | EntityKind::Extension)
                && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == function.as_str())
        }) else {
            eprintln!("error: the program has no function `{function}` to run");
            std::process::exit(1);
        };
        let mut roots = vec![main];
        roots.extend(proofs.iter().filter(|&&p| p != main));
        let mut lowered = match dark_lang_frontend::lower::lower(&mut fe, &roots) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        };
        if let Err(e) = fe.write_expansion_file() {
            eprintln!("warning: failed to write expansion file: {e}");
        }
        if args.dump_expansions && !fe.expansion_source().is_empty() {
            println!("{}", fe.expansion_source());
        }
        if consumer.seen_error() {
            std::process::exit(1);
        }
        // the program is checked as it was lowered: ownership and loans are about what the program says, and an optimizer or a
        // result-location rewrite (`rls` writes a returned struct straight into its slot) takes that apart
        {
            let mut registry = PassRegistry::new();
            register_standard(&mut registry);
            let pipeline = Pipeline::parse(
                "verify-structure, verify-types, verify-target-ops, bufferize, ownership",
                &registry,
            )
            .expect("valid check pipeline");
            let mut manager = PassManager::new();
            manager.set_pipeline(pipeline).keep_going(true);
            let codes = dark_lang_diagnostics::code_registry();
            let err_consumer: Arc<dyn Consumer> = StreamConsumer::stderr(ColorChoice::Auto);
            if manager
                .run(&lowered.built.ctx, &mut lowered.built.module, &err_consumer, &codes)
                .is_err()
            {
                std::process::exit(1);
            }
        }
        if args.release {
            // Optimize generic bodies once (`simplify`) before specializing. When targeting the
            // MLIR runner (`!args.no_jit`), use `specialize-for-mlir` so MLIR-compatible generic
            // functions stay generic through DIL and are specialized by MLIR's `gen-specialize`.
            let targeting_mlir = !args.no_jit
                || args.native
                || args.diff
                || args.dap
                || args.debug
                || args.jit_eager
                || args.check_memory;
            {
                let mut registry = PassRegistry::new();
                register_standard(&mut registry);
                let check_spec = if targeting_mlir {
                    "rls, verify-structure, verify-types, ownership, simplify, specialize-for-mlir, ownership-instances"
                } else {
                    "rls, verify-structure, verify-types, ownership, simplify, specialize, erase-generics, ownership-instances"
                };
                let pipeline = Pipeline::parse(check_spec, &registry)
                    .expect("valid check pipeline");
                let mut manager = PassManager::new();
                manager.set_pipeline(pipeline).keep_going(true);
                let codes = dark_lang_diagnostics::code_registry();
                let err_consumer: Arc<dyn Consumer> = StreamConsumer::stderr(ColorChoice::Auto);
                if manager
                    .run(&lowered.built.ctx, &mut lowered.built.module, &err_consumer, &codes)
                    .is_err()
                {
                    std::process::exit(1);
                }
            }
            let mut registry = PassRegistry::new();
            register_standard(&mut registry);
            let pipeline = Pipeline::parse(dark_lang_dil::parser::passes::OPT, &registry)
                .expect("valid OPT pipeline");
            let mut manager = PassManager::new();
            manager.set_pipeline(pipeline);
            let codes = dark_lang_diagnostics::code_registry();
            let err_consumer: Arc<dyn Consumer> = StreamConsumer::stderr(ColorChoice::Auto);
            if manager
                .run(&lowered.built.ctx, &mut lowered.built.module, &err_consumer, &codes)
                .is_err()
            {
                std::process::exit(1);
            }
        } else if !args.dump_ir {
            // Run fast O(N) Result Location Semantics + symbol DCE even in debug/dev runs so
            // large nested structs never copy multi-KB aggregates by value.
            let mut pipeline = Pipeline::new(dark_lang_dil::parser::pass::PassTarget::Module);
            pipeline.add(dark_lang_dil::parser::passes::RlsPass);
            pipeline.add(dark_lang_dil::parser::passes::SymbolDcePass::default());
            let mut manager = PassManager::new();
            manager.set_pipeline(pipeline);
            let codes = dark_lang_diagnostics::code_registry();
            let err_consumer: Arc<dyn Consumer> = StreamConsumer::stderr(ColorChoice::Auto);
            let _ = manager.run(&lowered.built.ctx, &mut lowered.built.module, &err_consumer, &codes);
        }
        if args.dump_ir {
            dark_lang_dil::parser::passes::number_made_names(&mut lowered.built.module);
            println!("{}", lowered.built.text());
        }
        #[cfg(feature = "run")]
        {
            // When JIT / `--native` / `--diff` / `--debug` / `--jit-eager` is enabled, route the
            // lowered DIL program through the full tiered JIT / native / debugger runner!
            let use_runner = !args.no_jit
                || args.native
                || args.diff
                || args.dap
                || args.debug
                || args.jit_eager
                || args.check_memory;
            if use_runner {
                use dark_lang_debugger::tool::{Job, Mode, PanicFormat, parse_value, run_built_with};
                let mode = if args.native {
                    Mode::Native
                } else if args.diff {
                    Mode::Diff
                } else if args.dap {
                    Mode::Dap
                } else if args.debug {
                    Mode::Debug
                } else {
                    Mode::Run
                };
                // (a `main` run through `std.start` was given them as its arguments)
                let values = match args
                    .run_args
                    .iter()
                    .filter(|_| !run_starts)
                    .map(|a| parse_value(a))
                    .collect::<Result<Vec<_>, _>>()
                {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("error: {e}");
                        std::process::exit(1);
                    }
                };
                let format = match args.panic {
                    PanicArg::Full => PanicFormat::Full,
                    PanicArg::Short => PanicFormat::Short,
                };
                let level = if args.release { args.opt.max(3) } else { args.opt };
                // hand down the front end's source/span mappers for diagnostics and stack traces
                lowered.built.ctx.extension::<dark_lang_dil::parser::ir::source::SourceRegistry>().hand_down();
                lowered.built.ctx.extension::<dark_lang_dil::parser::report::MapperSlot>().hand_down();
                let entry = lowered.roots.swap_remove(0).1;
                let built = lowered.built;
                release_front_end(fe);
                let result = run_built_with(
                    built,
                    Job {
                        file: args.input.clone(),
                        imports: args.imports.clone(),
                        function: entry,
                        args: values,
                        mode,
                        optimized: args.release,
                        level,
                        ulps: args.ulps,
                        ignore: args.ignore.clone(),
                        tier: !args.no_jit,
                        eager: args.jit_eager || args.release,
                        memory: memory_mode(args),
                    },
                    format,
                );
                match result {
                    Ok(()) => return,
                    Err(failure) => {
                        eprintln!("{}", failure.message());
                        std::process::exit(failure.exit_code());
                    }
                }
            }
        }
        let vm = dark_lang_dil::vm::Vm::new();
        #[cfg(feature = "run")]
        let memory = memory_mode(args);
        #[cfg(feature = "run")]
        memory.apply(&vm);
        let t_vm_load = std::time::Instant::now();
        // a release build was checked before it was optimized
        let loaded = if args.release { vm.add_optimized_named(&lowered.built, name) } else { vm.add_built_named(&lowered.built, name) };
        if let Err(e) = loaded {
            // the checks' own diagnostics are printed as they are; anything else gets a line to say what failed
            if e.contains("error[") {
                eprint!("{e}");
            } else {
                eprintln!("error: the lowered program doesn't load:\n{e}");
            }
            std::process::exit(1);
        }
        let t_vm_loaded = std::time::Instant::now();
        if timing {
            eprintln!(
                "[timing] vm: load={:.1}ms",
                (t_vm_loaded - t_vm_load).as_secs_f64() * 1000.0,
            );
        }
        let values: Vec<dark_lang_dil::vm::Value> = args
            .run_args
            .iter()
            .filter(|_| !run_starts)
            .map(|a| match a.parse::<i64>() {
                Ok(i) => dark_lang_dil::vm::Value::Int(i),
                Err(_) => match a.parse::<f64>() {
                    Ok(f) => dark_lang_dil::vm::Value::Float(f),
                    Err(_) => {
                        eprintln!("error: `--arg {a}` is not a number");
                        std::process::exit(1);
                    }
                },
            })
            .collect();
        let t_vm_call = std::time::Instant::now();
        let call_res = vm.call_traced(&lowered.roots[0].1, &values);
        if timing {
            eprintln!(
                "[timing] vm: call={:.1}ms",
                t_vm_call.elapsed().as_secs_f64() * 1000.0,
            );
        }
        match call_res {
            Ok(dark_lang_dil::vm::Value::Int(i)) => println!("{i}"),
            Ok(dark_lang_dil::vm::Value::Float(f)) => println!("{f}"),
            // a function that returns nothing
            Ok(dark_lang_dil::vm::Value::Struct(fields)) if fields.is_empty() => {}
            Ok(v) => println!("{v:?}"),
            Err(e) => {
                match args.panic {
                    PanicArg::Full => eprintln!("{}", e.render()),
                    PanicArg::Short => eprintln!("{}", e.render_short()),
                }
                std::process::exit(101);
            }
        }
        #[cfg(feature = "run")]
        if let Err(e) = memory.finish(&vm) {
            eprintln!("{e}");
            std::process::exit(1);
        }
    } else if args.dump_expansions && !fe.expansion_source().is_empty() {
        println!("{}", fe.expansion_source());
    }
}

/// How `--check-memory`, `--no-leak-report`, `--fail-on-leaks` and `--accounting` ask a run's memory to be watched.
#[cfg(feature = "run")]
fn memory_mode(args: &Args) -> dark_lang_debugger::tool::MemoryMode {
    dark_lang_debugger::tool::MemoryMode {
        check: args.check_memory,
        report: !args.no_leak_report,
        fail_on_leaks: args.fail_on_leaks,
        accounting: args.accounting.unwrap_or(if args.release { AccountingArg::Off } else { AccountingArg::Full }).into(),
    }
}

/// Called once the program is lowered and before it runs: frees what the front end built and gives the pages back, so the VM and the JIT don't allocate on
/// top of it for the length of the run.
fn release_front_end(front_end: dark_lang_frontend::session::Frontend) {
    drop(front_end);
    // SAFETY: only frees what mimalloc holds that is no longer in use
    unsafe { libmimalloc_sys::mi_collect(true) };
}

/// Generates a clean C11 / C++ (`extern "C"`) header file for all `@export` functions and
/// `@repr(c)` structs/enums declared in `program` (`dark --emit-header <path.h>`).
#[cfg(feature = "run")]
fn generate_c_export_header(
    fe: &dark_lang_frontend::session::Frontend,
    program: dark_lang_frontend::ids::FileId,
    roots: &[dark_lang_frontend::ids::EntityId],
) -> String {
    use std::collections::HashSet;
    use std::fmt::Write as _;
    use dark_lang_frontend::comptime::value::CtValue;
    use dark_lang_frontend::ids::{EntityId, TypeId};
    use dark_lang_frontend::types::header::{Header, Mode, ParamKind};
    use dark_lang_frontend::types::ty::{FloatFormat, Type};
    use dark_lang_frontend::units::entity::EntityKind;

    let ids = fe.session.stores.identifiers();

    fn dark_ty_to_c(
        fe: &dark_lang_frontend::session::Frontend,
        ty: TypeId,
        seen_structs: &mut Vec<EntityId>,
        emitted_set: &mut HashSet<EntityId>,
    ) -> String {
        let ids = fe.session.stores.identifiers();
        match fe.session.types.get(ty) {
            Type::Unit | Type::Never => "void".to_owned(),
            Type::Mask { lanes: 1, .. } => "bool".to_owned(),
            Type::Int { bits, lanes: 1, signed, .. } => match (*bits, *signed) {
                (8, true) => "int8_t".to_owned(),
                (8, false) => "uint8_t".to_owned(),
                (16, true) => "int16_t".to_owned(),
                (16, false) => "uint16_t".to_owned(),
                (32, true) => "int32_t".to_owned(),
                (32, false) => "uint32_t".to_owned(),
                (64, true) => "int64_t".to_owned(),
                (64, false) => "uint64_t".to_owned(),
                _ => "int64_t".to_owned(),
            },
            Type::Index { signed: true } => "intptr_t".to_owned(),
            Type::Index { signed: false } => "size_t".to_owned(),
            Type::Float { format: FloatFormat::F32, lanes: 1, .. } => "float".to_owned(),
            Type::Float { format: FloatFormat::F64, lanes: 1, .. } => "double".to_owned(),
            Type::Ptr { pointee } => {
                let inner = dark_ty_to_c(fe, *pointee, seen_structs, emitted_set);
                if inner == "void" { "void *".to_owned() } else { format!("{inner} *") }
            }
            Type::Nominal { entity, args } => {
                let ent = fe.session.entities.get(*entity);
                let name = ent.name.map(|n| ids.get(n)).unwrap_or("");
                if name == "Ptr"
                    && let Some(CtValue::Type(inner_ty)) = args.first()
                {
                    let inner = dark_ty_to_c(fe, *inner_ty, seen_structs, emitted_set);
                    return if inner == "void" { "void *".to_owned() } else { format!("{inner} *") };
                }
                if name == "Option"
                    && let Some(CtValue::Type(inner_ty)) = args.first()
                {
                    return dark_ty_to_c(fe, *inner_ty, seen_structs, emitted_set);
                }
                if !name.is_empty() && emitted_set.insert(*entity) {
                    seen_structs.push(*entity);
                }
                if name.is_empty() { "void *".to_owned() } else { name.to_owned() }
            }
            _ => "void *".to_owned(),
        }
    }

    let mut out = String::new();
    out.push_str("/* Auto-generated C/C++ header from Dark (`dark --emit-header`) */\n");
    out.push_str("#pragma once\n\n");
    out.push_str("#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n\n");
    out.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n");

    let mut referenced_types: Vec<EntityId> = Vec::new();
    let mut seen_types: HashSet<EntityId> = HashSet::new();
    let mut fn_decls = String::new();

    // Also include any top-level `@repr(c)` structs declared directly in `program`.
    for i in 0..fe.session.entities.len() {
        let e = EntityId::new(i as i32);
        let ent = fe.session.entities.get(e);
        if ent.file != program || !matches!(ent.kind, EntityKind::Struct | EntityKind::Union) {
            continue;
        }
        if let Some(Header::Record(rh)) = fe.session.entities.header(e)
            && rh.params.is_empty()
            && rh.repr.iter().any(|&r| matches!(ids.get(r), "c" | "packed"))
            && seen_types.insert(e)
        {
            referenced_types.push(e);
        }
    }

    for &e in roots {
        let Some(Header::Function(h)) = fe.session.entities.header(e) else {
            continue;
        };
        let Some(ref exp) = h.export else {
            continue;
        };
        let ret_c = h
            .result
            .map(|r| dark_ty_to_c(fe, r, &mut referenced_types, &mut seen_types))
            .unwrap_or_else(|| "void".to_owned());
        let mut params_c = Vec::new();
        for p in &h.params {
            if p.kind != ParamKind::Run {
                continue;
            }
            let pname = ids.get(p.name);
            let mut pty_c = dark_ty_to_c(fe, p.ty, &mut referenced_types, &mut seen_types);
            if p.mode == Mode::Inout {
                pty_c = format!("{pty_c} *");
            }
            params_c.push(format!("{pty_c} {pname}"));
        }
        let pl = if params_c.is_empty() { "void".to_owned() } else { params_c.join(", ") };
        let _ = writeln!(fn_decls, "{ret_c} {}({pl});", exp.symbol);
    }

    // Emit referenced `@repr(c)` structs / unions before function prototypes.
    let mut idx = 0;
    while idx < referenced_types.len() {
        let e = referenced_types[idx];
        idx += 1;
        let ent = fe.session.entities.get(e);
        let Some(name_id) = ent.name else {
            continue;
        };
        let name = ids.get(name_id);
        if let Some(Header::Record(rh)) = fe.session.entities.header(e)
            && rh.params.is_empty()
        {
            let kw = if ent.kind == EntityKind::Union { "union" } else { "struct" };
            let _ = writeln!(out, "typedef {kw} {name} {{");
            for f in &rh.fields {
                if f.compile_time {
                    continue;
                }
                let fname = ids.get(f.name);
                let fty = dark_ty_to_c(fe, f.ty, &mut referenced_types, &mut seen_types);
                let _ = writeln!(out, "    {fty} {fname};");
            }
            let _ = writeln!(out, "}} {name};\n");
        }
    }

    out.push_str(&fn_decls);
    out.push_str("\n#ifdef __cplusplus\n}\n#endif\n");
    out
}
