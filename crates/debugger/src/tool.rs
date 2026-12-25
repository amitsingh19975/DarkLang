//! What `dark-dbg` and `dark run` do with a program: open the debugger, compare the VM with the JIT, or run natively for `lldb`/`gdb`.

use dark_lang_dil::vm::{Value, Vm};

/// The host functions every program run by this tool can call: `log`, and the stack probes (`stack_used`, `stack_capacity`).
fn host_functions(vm: &Vm) -> Result<(), String> {
    // (the GPU is looked for when the first kernel is launched, so a program without one pays nothing)
    // (the vendors' own drivers first: PTX or GCN from the body, and the assembly a kernel writes, only run there)
    #[cfg(feature = "gpu-native")]
    dark_lang_gpu_native::driver::install(vm);
    // (Metal itself before WebGPU: the same GPU, with what WGSL cannot say)
    #[cfg(feature = "gpu-metal")]
    dark_lang_gpu_metal::install(vm);
    #[cfg(feature = "webgpu")]
    dark_lang_webgpu::install(vm);
    vm.add_host_function("log", |args| Ok(args[0].clone()))?;
    vm.add_stack_probes()
}

pub fn parse_value(arg: &str) -> Result<Value, String> {
    if let Ok(n) = arg.parse::<i64>() {
        Ok(Value::Int(n))
    } else {
        arg.parse::<f64>()
            .map(Value::Float)
            .map_err(|_| format!("`{arg}` is not a number"))
    }
}

/// Lets the VM run inline assembly (it compiles each block to a function when it first runs it). The assembler makes its JIT only when a block runs, so a
/// program without assembly pays nothing. Without the `jit` feature there is none, and a block is an error that says so.
#[allow(unused_variables)]
fn install_assembler(vm: &Vm, orc: Option<std::sync::Arc<dark_lang_mlir::orc::OrcJit>>) {
    #[cfg(feature = "jit")]
    {
        let jit = match orc {
            Some(orc) => dark_lang_mlir::asm_jit::AsmJit::with_jit(orc),
            None => dark_lang_mlir::asm_jit::AsmJit::lazy(),
        };
        vm.set_asm_compiler(Some(std::sync::Arc::new(jit)));
    }
}

/// Configures a worker [`Vm`] for Layer 3 isolated subprocess execution (attaching lazy inline-asm JIT when built with `jit`).
pub fn configure_isolated_vm(vm: &Vm) {
    #[cfg(feature = "jit")]
    {
        dark_lang_mlir::guard::install();
        install_assembler(vm, None);
    }
    #[cfg(not(feature = "jit"))]
    {
        let _ = vm;
    }
}

#[cfg(feature = "jit")]
struct Native(Vec<dark_lang_mlir::inspect::Stage>);

#[cfg(feature = "jit")]
impl crate::NativeViews for Native {
    fn stages(&self) -> Vec<String> {
        self.0.iter().map(|s| s.name.to_owned()).collect()
    }

    fn function(&self, stage: usize, function: &str) -> Result<crate::NativeCode, String> {
        let s = self.0.get(stage).ok_or("no such stage")?;
        let (text, lines) =
            dark_lang_mlir::inspect::function_lines(s, function).ok_or_else(|| {
                format!(
                    "`{function}` is not in the {} (inlined or removed?)",
                    s.name
                )
            })?;
        // the lines of the stages are 1 based, the debugger's 0 based
        Ok(crate::NativeCode {
            text,
            lines: lines.into_iter().map(|l| l.map(|l| l - 1)).collect(),
        })
    }
}

/// The `diff` command: the program, its entry and arguments, compared in the VM and in the JIT.
#[cfg(feature = "jit")]
struct Compare {
    source: String,
    function: String,
    args: Vec<Value>,
    level: u8,
    ignore: Vec<String>,
}

#[cfg(feature = "jit")]
impl crate::Differ for Compare {
    fn diff(&self, ulps: u64, ignore: &[String]) -> Result<crate::DiffOutcome, String> {
        use dark_lang_mlir::diff::{Options, compare_options, show_bits};
        let report = compare_options(
            &self.source,
            &self.function,
            &self.args,
            &Options {
                level: self.level,
                ulps,
                ignore: self
                    .ignore
                    .iter()
                    .cloned()
                    .chain(ignore.iter().cloned())
                    .collect(),
            },
            &host_functions,
        )?;
        let mut lines = vec![
            format!(
                "VM:  {:?}   ({} values traced)",
                report.vm.result,
                report.vm.trace.len()
            ),
            format!(
                "JIT: {:?}   ({} values traced, -O{})",
                report.jit.result,
                report.jit.trace.len(),
                self.level
            ),
        ];
        let Some(d) = &report.divergence else {
            lines.extend(report.notes.iter().map(|n| format!("note: {n}")));
            lines.push(format!(
                "the VM and the JIT agree on every value ({} sites)",
                report.sites.len()
            ));
            return Ok(crate::DiffOutcome { lines, site: None });
        };
        let shown = |side: &Option<(u64, u64)>| match side {
            Some((_, bits)) => show_bits(d.site.as_ref(), *bits),
            None => "(its run had ended)".to_owned(),
        };
        let Some(site) = &d.site else {
            lines.push(format!(
                "the runs differ at value #{} (a site that is not in the table)",
                d.at
            ));
            return Ok(crate::DiffOutcome { lines, site: None });
        };
        lines.extend(report.notes.iter().map(|n| format!("note: {n}")));
        lines.push(format!(
            "the first difference is value #{}{}: @{} {} : {}",
            d.at,
            d.thread
                .map(|t| format!(" of thread {t}"))
                .unwrap_or_default(),
            site.function,
            site.value,
            site.ty
        ));
        lines.push(format!("  VM:  {}", shown(&d.vm)));
        lines.push(format!("  JIT: {}", shown(&d.jit)));
        if let Some(hint) = dark_lang_mlir::diff::address_hint(d) {
            lines.push(format!("  hint: {hint}"));
        }
        // which time that value is computed (the runs agreed on all the earlier ones)
        let stream = match d.thread {
            Some(t) => &report.vm.threads[t.min(report.vm.threads.len().saturating_sub(1))],
            None => &report.vm.trace,
        };
        let nth = stream[..=d.at.min(stream.len().saturating_sub(1))]
            .iter()
            .filter(|(id, _)| *id == site.id)
            .count()
            .max(1) as u32;
        Ok(crate::DiffOutcome {
            lines,
            site: Some(crate::DiffSite {
                function: site.function.clone(),
                value: site.value.trim_start_matches('%').to_owned(),
                nth,
            }),
        })
    }
}

/// What to do with the program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Just run it in the VM and print the result.
    Run,
    /// The terminal debugger.
    Debug,
    /// Debug Adapter Protocol (DAP) server over stdin/stdout (`--dap`).
    Dap,
    /// The VM against the JIT, printed (`--diff`).
    Diff,
    /// Run in the JIT with its code visible to `lldb`/`gdb` (`--native`).
    Native,
}

/// A program, the function to run with its arguments, and how.
pub struct Job {
    pub file: String,
    /// `ALIAS=PATH`: modules that are part of the program (see `dark_lang_dil::parser::ir::dilm::import_module`).
    pub imports: Vec<String>,
    pub function: String,
    pub args: Vec<Value>,
    pub mode: Mode,
    /// The module was checked and then optimized (a release build), so loading it does not check its ownership again.
    pub optimized: bool,
    /// The LLVM optimization level of native code (0 to 3).
    pub level: u8,
    pub ulps: u64,
    pub ignore: Vec<String>,
    /// For [`Mode::Run`]: let the JIT take hot functions and hot loops (tiering and on-stack replacement), not only the interpreter.
    pub tier: bool,
    /// With `tier`: compile every function before the run, so the first call is native, instead of when it gets hot.
    pub eager: bool,
    /// For [`Mode::Run`]: how memory is watched.
    pub memory: MemoryMode,
}

/// What a run says about the program's memory.
#[derive(Clone, Copy, Debug)]
pub struct MemoryMode {
    /// Check every load and store against the heap's blocks (out of bounds, use after free, reads of bytes never written). Native code is
    /// checked too (its `ptr` and `memref` accesses).
    pub check: bool,
    /// Print what was never freed (and the bad frees) when the run ends.
    pub report: bool,
    /// End with an error when there is something to report.
    pub fail_on_leaks: bool,
    /// How much the heap keeps account of (`Full` unless the program's memory was verified another way).
    pub accounting: dark_lang_dil::vm::heap::Accounting,
}

impl Default for MemoryMode {
    fn default() -> Self {
        MemoryMode {
            check: false,
            report: true,
            fail_on_leaks: false,
            accounting: dark_lang_dil::vm::heap::Accounting::Full,
        }
    }
}

impl MemoryMode {
    /// Sets `vm` up to watch memory this way: before it loads the program.
    pub fn apply(&self, vm: &Vm) {
        vm.set_accounting(self.accounting);
        vm.set_check_memory(self.check);
        // with `fail_on_leaks` the report is made (and printed) by `finish`, once
        vm.set_leak_report(self.report && !self.fail_on_leaks);
    }

    /// After the run: with `fail_on_leaks`, prints the report if there is one and turns it into the run's failure.
    pub fn finish(&self, vm: &Vm) -> Result<(), String> {
        if !self.fail_on_leaks {
            return Ok(());
        }
        let report = vm.leak_report();
        if report.is_clean() {
            return Ok(());
        }
        if self.report {
            eprint!("{}", report.render());
        }
        Err(format!(
            "memory: {} block(s) never freed, {} bad free(s)",
            report.leaks.len(),
            report.bad.len()
        ))
    }
}

/// How a panic is written when the function that was run ends in one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanicFormat {
    /// The report with the source it marks, then the stack.
    Full,
    /// Two lines, as Rust writes a panic: where it happened, and the message.
    Short,
}

/// Why a job failed. A function that ends in a panic (or any error of the program) is different from a job that could not run (no such file, a program that
/// does not check): the first is the program's, and a command line gives it its own exit status.
#[derive(Debug)]
pub enum Failure {
    /// The job could not be done.
    Error(String),
    /// The function ran and ended in a panic or an error: the text to show.
    Panic(String),
}

impl Failure {
    pub fn message(&self) -> &str {
        match self {
            Failure::Error(m) | Failure::Panic(m) => m,
        }
    }

    /// The status a command line exits with: 1 for a job that could not run, 101 for a program that panicked (as Rust's).
    pub fn exit_code(&self) -> i32 {
        match self {
            Failure::Error(_) => 1,
            Failure::Panic(_) => 101,
        }
    }
}

impl From<String> for Failure {
    fn from(message: String) -> Failure {
        Failure::Error(message)
    }
}

static SHORT_PANIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The text for a function that ended in `error`: the panic as asked, and a line for what the stop left allocated.
fn stopped(vm: &Vm, error: &dark_lang_dil::vm::backtrace::VmError) -> Failure {
    // an error that never reached the program (no such function, a call that does not fit) is the job's, not a panic
    if error.report.is_none() && error.backtrace.frames.is_empty() {
        return Failure::Error(error.message.clone());
    }
    let mut text = if SHORT_PANIC.load(std::sync::atomic::Ordering::Relaxed) {
        error.render_short()
    } else {
        error.render()
    };
    let (blocks, bytes) = vm.leak_report().stopped();
    if blocks > 0 {
        text.push_str(&format!("\nnote: {blocks} block{} ({bytes} byte{}) allocated by the call were left allocated: nothing is unwound", if blocks == 1 { "" } else { "s" }, if bytes == 1 { "" } else { "s" }));
    }
    Failure::Panic(text)
}

/// [`run`], with how a panic is written, and a failure that tells a panic from a job that could not run.
pub fn run_with(job: Job, format: PanicFormat) -> Result<(), Failure> {
    SHORT_PANIC.store(
        format == PanicFormat::Short,
        std::sync::atomic::Ordering::Relaxed,
    );
    let source = std::fs::read_to_string(&job.file).map_err(|e| format!("{}: {e}", job.file))?;
    let source = if job.imports.is_empty() {
        source
    } else {
        unit_source(&job.file, &source, &job.imports)?
    };
    run_job_source(source, job)
}

/// Runs an in-memory DIL source string (e.g., freshly lowered from a `.dk` file) through the
/// full VM / tiered JIT / `--native` / `--diff` / `--debug` runner.
pub fn run_source_with(source: String, job: Job, format: PanicFormat) -> Result<(), Failure> {
    SHORT_PANIC.store(
        format == PanicFormat::Short,
        std::sync::atomic::Ordering::Relaxed,
    );
    run_job_source(source, job)
}

/// Prints what a run returned: for an IR file the value itself.
fn show(file: &str, function: &str, args: &[Value], result: &Value) {
    if file.ends_with(".dil") {
        println!("{}", plain(result));
    } else {
        println!("{function}({args:?}) = {result:?}");
    }
}

/// A value as IR writes it: a number, or its fields or lanes in brackets.
fn plain(value: &Value) -> String {
    let list = |all: &mut dyn Iterator<Item = Value>| all.map(|v| plain(&v)).collect::<Vec<_>>().join(", ");
    match value {
        Value::Int(v) => v.to_string(),
        Value::Float(v) => format!("{v:?}"),
        Value::Wide(v) => v.to_string(),
        Value::BigFloat(v) => v.to_string(),
        Value::Struct(fields) => format!("{{{}}}", list(&mut fields.iter().cloned())),
        Value::Vector(lanes) => format!("[{}]", list(&mut lanes.iter().cloned())),
        Value::Simd(_) => format!("{value:?}"),
    }
}

/// Loads `built` into `vm`, as what `job` says it is.
fn load(vm: &Vm, built: &dark_lang_dil::builder::Built, job: &Job) -> Result<(), String> {
    if job.optimized { vm.add_optimized_named(built, &job.file) } else { vm.add_built_named(built, &job.file) }.map(drop)
}

/// Runs a pre-built in-memory DIL module directly through the VM / tiered JIT runner without
/// serializing to text and re-parsing. Falls back to text only for `--native`, `--diff`, and `--debug`.
pub fn run_built_with(
    built: dark_lang_dil::builder::Built,
    job: Job,
    format: PanicFormat,
) -> Result<(), Failure> {
    SHORT_PANIC.store(
        format == PanicFormat::Short,
        std::sync::atomic::Ordering::Relaxed,
    );
    if job.mode == Mode::Run {
        let has_gpu_launch = built
            .module
            .ops
            .iter()
            .any(|(_, op)| built.module.get_string(op.name) == "gpu.launch");
        #[cfg(feature = "jit")]
        if job.tier && !has_gpu_launch {
            return run_tiered_built(
                &job.file,
                built,
                &job.function,
                &job.args,
                job.level,
                job.eager,
                job.memory,
                job.optimized,
            );
        }
        let vm = Vm::new();
        job.memory.apply(&vm);
        host_functions(&vm)?;
        install_assembler(&vm, None);
        load(&vm, &built, &job)?;
        let result = vm.call_traced(&job.function, &job.args).map_err(|e| {
            vm.set_leak_report(false);
            stopped(&vm, &e)
        })?;
        show(&job.file, &job.function, &job.args, &result);
        return Ok(job.memory.finish(&vm)?);
    }
    if job.mode == Mode::Dap {
        let vm = std::sync::Arc::new(Vm::new());
        job.memory.apply(&vm);
        vm.set_leak_report(false);
        host_functions(&vm)?;
        install_assembler(&vm, None);
        load(&vm, &built, &job)?;
        drop(built);
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let mut reader = stdin.lock();
        let mut writer = stdout.lock();
        let is_dk = job.file.ends_with(".dk");
        let _ = crate::dap::serve_vm(
            vm,
            job.function,
            job.args,
            is_dk,
            &mut reader,
            &mut writer,
        )?;
        return Ok(());
    }
    if job.mode == Mode::Debug {
        let vm = Vm::new();
        job.memory.apply(&vm);
        vm.set_leak_report(false);
        host_functions(&vm)?;
        install_assembler(&vm, None);
        // Load the in-memory `Built` directly so front-end `.dk` `SourceRegistry` / `Loc::Source`
        // spans stay intact (serializing to DIL text would strip front-end source locations).
        let text_for_jit = built.text();
        load(&vm, &built, &job)?;
        drop(built);
        let debugger = crate::Debugger::attach(&vm)?;
        let is_dk = job.file.ends_with(".dk");
        if is_dk {
            debugger.set_source_is_ir(false);
            debugger.set_view(crate::View::Source);
        }
        #[cfg(feature = "jit")]
        {
            let (engine, source, checked, level) = (
                debugger.handle(),
                text_for_jit.clone(),
                job.memory.check,
                job.level,
            );
            std::thread::spawn(move || {
                match dark_lang_mlir::inspect::stages_checked(&source, level, checked) {
                    Ok(stages) => engine.set_native_views(std::sync::Arc::new(Native(stages))),
                    Err(why) => engine.say(format!(
                        "no native views: {}",
                        why.lines().next().unwrap_or("")
                    )),
                }
            });
        }
        #[cfg(feature = "jit")]
        debugger.set_differ(std::sync::Arc::new(Compare {
            source: text_for_jit,
            function: job.function.clone(),
            args: job.args.clone(),
            level: job.level,
            ignore: job.ignore.clone(),
        }));
        let result = vm.call(&job.function, &job.args);
        debugger.finish(match result {
            Ok(v) => format!("{} = {v:?}", job.function),
            Err(e) => format!("{} failed: {e}", job.function),
        });
        return Ok(());
    }
    let text = built.text();
    drop(built);
    run_job_source(text, job)
}

/// The program of `file` with the modules it imports (`--import ALIAS=PATH`) made part of it, as one source: what every way of running a program here takes.
fn unit_source(file: &str, source: &str, imports: &[String]) -> Result<String, String> {
    use dark_lang_dil::parser::ir::{context::Context, dilm::import_module, dumper::Writer};
    let ctx = std::sync::Arc::new(Context::new());
    let mut module = dark_lang_dil::vm::parse_module(&ctx, source, file)?;
    for import in imports {
        import_module(&ctx, &mut module, import).map_err(|e| format!("--import {import}: {e}"))?;
    }
    let mut text = String::new();
    Writer::new(&mut text).write_module(&ctx, &module).map_err(|e| e.to_string())?;
    Ok(text)
}

/// Does the job: opens the debugger, compares the VM with the JIT, or runs natively for an attached debugger.
pub fn run(job: Job) -> Result<(), String> {
    let source = std::fs::read_to_string(&job.file).map_err(|e| format!("{}: {e}", job.file))?;
    let source = if job.imports.is_empty() {
        source
    } else {
        unit_source(&job.file, &source, &job.imports)?
    };
    run_job_source(source, job).map_err(|f| f.message().to_owned())
}

fn run_job_source(source: String, job: Job) -> Result<(), Failure> {
    let Job {
        file,
        imports: _,
        optimized: _,
        function,
        args: values,
        mode,
        level,
        ulps,
        ignore,
        tier,
        eager,
        memory,
    } = job;
    let _ = (ulps, &ignore);
    if mode == Mode::Run {
        #[cfg(feature = "jit")]
        // (a kernel is the VM's: it runs on a device or on the CPU there, and has no form for the JIT)
        if tier && !source.contains("gpu.launch") {
            return run_tiered(&file, &source, &function, &values, level, eager, memory);
        }
        let _ = tier;
        let vm = Vm::new();
        memory.apply(&vm);
        host_functions(&vm)?;
        install_assembler(&vm, None);
        vm.add_source_named(&source, &file)?;
        let result = vm.call_traced(&function, &values).map_err(|e| {
            // a run that failed freed nothing on its way out: what it left is said once, not as leaks
            vm.set_leak_report(false);
            stopped(&vm, &e)
        })?;
        show(&file, &function, &values, &result);
        return Ok(memory.finish(&vm)?);
    }
    if mode == Mode::Dap {
        let vm = std::sync::Arc::new(Vm::new());
        memory.apply(&vm);
        vm.set_leak_report(false);
        host_functions(&vm)?;
        install_assembler(&vm, None);
        vm.add_source_named(&source, &file)?;
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let mut reader = stdin.lock();
        let mut writer = stdout.lock();
        let _ = crate::dap::serve_vm(vm, function, values, false, &mut reader, &mut writer)?;
        return Ok(());
    }
    if mode == Mode::Native {
        #[cfg(feature = "jit")]
        return Ok(native_run(&file, &source, &function, &values, level)?);
        #[cfg(not(feature = "jit"))]
        return Err(Failure::Error("--native needs the `jit` feature".into()));
    }
    if mode == Mode::Diff {
        #[cfg(feature = "jit")]
        return Ok(differential(
            &source, &function, &values, level, ulps, &ignore,
        )?);
        #[cfg(not(feature = "jit"))]
        return Err(Failure::Error("--diff needs the `jit` feature".into()));
    }
    let vm = Vm::new();
    // a debug build keeps the account of what the program allocates (`info heap`), and `--check-memory` stops at the access that is wrong
    memory.apply(&vm);
    vm.set_leak_report(false);
    host_functions(&vm)?;
    install_assembler(&vm, None);
    vm.add_source_named(&source, &file)?;
    let debugger = crate::Debugger::attach(&vm)?;
    // the native stages take a moment to compile: the screen is up first and the tabs appear when they are ready
    #[cfg(feature = "jit")]
    {
        let (engine, source, checked) = (debugger.handle(), source.clone(), memory.check);
        // (with `--check-memory` the views are of the code with its checks in, as the JIT builds it)
        std::thread::spawn(move || {
            match dark_lang_mlir::inspect::stages_checked(&source, level, checked) {
                Ok(stages) => engine.set_native_views(std::sync::Arc::new(Native(stages))),
                Err(why) => engine.say(format!(
                    "no native views: {}",
                    why.lines().next().unwrap_or("")
                )),
            }
        });
    }
    #[cfg(feature = "jit")]
    debugger.set_differ(std::sync::Arc::new(Compare {
        source: source.clone(),
        function: function.clone(),
        args: values.clone(),
        level,
        ignore: ignore.clone(),
    }));
    #[cfg(not(feature = "jit"))]
    let _ = level;
    let result = vm.call(&function, &values);
    debugger.finish(match result {
        Ok(v) => format!("{function} = {v:?}"),
        Err(e) => format!("{function} failed: {e}"),
    });
    Ok(())
}

#[cfg(feature = "jit")]
fn differential(
    source: &str,
    function: &str,
    args: &[Value],
    level: u8,
    ulps: u64,
    ignore: &[String],
) -> Result<(), String> {
    use dark_lang_mlir::diff::{Options, compare_options, show_bits};
    let report = compare_options(
        source,
        function,
        args,
        &Options {
            level,
            ulps,
            ignore: ignore.to_vec(),
        },
        &host_functions,
    )?;
    println!(
        "{function}({args:?}) in the VM:  {:?}   ({} values traced)",
        report.vm.result,
        report.vm.trace.len()
    );
    println!(
        "{function}({args:?}) in the JIT: {:?}   ({} values traced, -O{level})",
        report.jit.result,
        report.jit.trace.len()
    );
    for note in &report.notes {
        println!("\nnote: {note}");
    }
    let Some(d) = &report.divergence else {
        println!(
            "\nthe VM and the JIT agree on every value ({} sites)",
            report.sites.len()
        );
        return Ok(());
    };
    match d.thread {
        Some(t) => println!("\nthe first difference is value #{} of thread {t}:", d.at),
        None => println!("\nthe first difference is value #{} of the run:", d.at),
    }
    match &d.site {
        Some(site) => println!("  @{} {} : {}", site.function, site.value, site.ty),
        None => println!("  (a site that is not in the table)"),
    }
    let shown = |side: &Option<(u64, u64)>| match side {
        Some((_, bits)) => show_bits(d.site.as_ref(), *bits),
        None => "(its run had ended)".to_owned(),
    };
    println!("  VM:  {}\n  JIT: {}", shown(&d.vm), shown(&d.jit));
    if let Some(hint) = dark_lang_mlir::diff::address_hint(d) {
        println!("  hint: {hint}");
    }
    println!("\nthe values before it (both agreed):");
    let stream = match d.thread {
        Some(t) => &report.vm.threads[t.min(report.vm.threads.len().saturating_sub(1))],
        None => &report.vm.trace,
    };
    for (id, bits) in
        stream[d.at.saturating_sub(5).min(stream.len())..d.at.min(stream.len())].iter()
    {
        let site = report.sites.iter().find(|s| s.id == *id);
        println!(
            "  {} {} = {}",
            site.map(|s| format!("@{}", s.function)).unwrap_or_default(),
            site.map(|s| s.value.as_str()).unwrap_or("?"),
            show_bits(site, *bits)
        );
    }
    if let Some(site) = &d.site {
        match dark_lang_mlir::inspect::stages(&report.program, level) {
            Ok(stages) => {
                for stage in ["dil", "mlir", "optimized", "asm"] {
                    if let Some(s) = stages.iter().find(|s| s.name == stage) {
                        println!("\n── @{} at the stage `{stage}` ──", site.function);
                        match dark_lang_mlir::inspect::function_text(
                            s.name,
                            &s.text,
                            &site.function,
                        ) {
                            Some(text) => println!("{text}"),
                            None => println!("(not in this stage)"),
                        }
                    }
                }
            }
            Err(why) => println!("\n(no stages: {})", why.lines().next().unwrap_or("")),
        }
    }
    std::process::exit(2);
}

/// The VM and the tiering of a program whose functions are all compiled natively, registered with debuggers: what `--native` runs.
#[cfg(feature = "jit")]
pub(crate) fn native_prepare(
    file: &str,
    source: &str,
    function: &str,
    level: u8,
) -> Result<(Vm, std::sync::Arc<dark_lang_mlir::tier::Tiering>, String), String> {
    use std::sync::Arc;
    let path = std::fs::canonicalize(file)
        .map_err(|e| format!("{file}: {e}"))?
        .to_string_lossy()
        .into_owned();
    let runtime = Arc::new(dark_lang_common::runtime::Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    host_functions(&vm)?;
    vm.add_source_named(source, &path)?;
    let orc = Arc::new(dark_lang_mlir::orc::OrcJit::new()?);
    install_assembler(&vm, Some(orc.clone()));
    // from here on what is compiled carries the file name and its line tables, and is registered with debuggers
    orc.enable_debugger_support(&path)?;
    let tiering = Arc::new(dark_lang_mlir::tier::Tiering::start_with(
        runtime,
        Some(orc),
        source,
        dark_lang_mlir::tier::Policy {
            threshold: 1,
            level,
            check: false,
        },
    )?);
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(120));
    let id = vm
        .function_id(function)
        .ok_or_else(|| format!("no function `{function}`"))?;
    if tiering.outcome(id) != Some(dark_lang_mlir::tier::Outcome::Native) {
        return Err(format!(
            "`{function}` was not compiled by the JIT: {:?}",
            tiering.outcome(id)
        ));
    }
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    Ok((vm, tiering, path))
}

/// Runs the function natively, with the JIT's code visible to `lldb`/`gdb`, and waits for them (Enter runs it, again and again).
#[cfg(feature = "jit")]
fn native_run(
    file: &str,
    source: &str,
    function: &str,
    args: &[Value],
    level: u8,
) -> Result<(), String> {
    use std::io::BufRead;
    let (vm, _tiering, path) = native_prepare(file, source, function, level)?;
    let pid = std::process::id();
    println!("the functions of {path} are compiled (-O{level}) and registered with debuggers.\n");
    println!("attach a debugger to this process:\n");
    println!("  lldb -p {pid}");
    println!(
        "    (lldb) breakpoint set -n {function}              # or: breakpoint set -f {path} -l LINE"
    );
    println!("    (lldb) continue");
    println!("  gdb -p {pid}      (same breakpoints, `break {function}`)\n");
    println!(
        "then press Enter here to run {function}({args:?}); the debugger stops in the JIT's code. In lldb: `thread step-inst`, `next`, `register read`, `disassemble`."
    );
    println!("Enter runs it again; `q` Enter quits.");
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        if line.map_err(|e| e.to_string())?.trim() == "q" {
            break;
        }
        println!("{function}({args:?}) = {:?}", vm.call(function, args));
        println!("(Enter to run again, q to quit)");
    }
    Ok(())
}

/// `Mode::Run` with the JIT on a pre-built in-memory DIL module (no text serialization or re-parse).
#[cfg(feature = "jit")]
fn run_tiered_built(
    file: &str,
    built: dark_lang_dil::builder::Built,
    function: &str,
    args: &[Value],
    level: u8,
    eager: bool,
    memory: MemoryMode,
    optimized: bool,
) -> Result<(), Failure> {
    use std::sync::Arc;
    let runtime = Arc::new(dark_lang_common::runtime::Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    memory.apply(&vm);
    host_functions(&vm)?;
    install_assembler(&vm, None);
    if optimized { vm.add_optimized_named(&built, file)? } else { vm.add_built_named(&built, file)? };
    let tiering = Arc::new(dark_lang_mlir::tier::Tiering::start(
        runtime,
        &built,
        dark_lang_mlir::tier::Policy {
            level,
            check: memory.check,
            ..Default::default()
        },
    )?);
    drop(built);
    if eager {
        for (_, id) in tiering.functions().to_vec() {
            tiering.request(id);
        }
        tiering.wait_idle(std::time::Duration::from_secs(120));
    }
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    vm.set_osr_hook(Some(tiering.osr_hook()));
    let result = vm.call_traced(function, args).map_err(|e| {
        vm.set_leak_report(false);
        stopped(&vm, &e)
    })?;
    show(file, function, args, &result);
    Ok(memory.finish(&vm)?)
}

/// `Mode::Run` with the JIT: functions that are called a lot and loops that run a lot move into native code while the program runs.
#[cfg(feature = "jit")]
fn run_tiered(
    file: &str,
    source: &str,
    function: &str,
    args: &[Value],
    level: u8,
    eager: bool,
    memory: MemoryMode,
) -> Result<(), Failure> {
    use std::sync::Arc;
    let runtime = Arc::new(dark_lang_common::runtime::Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    memory.apply(&vm);
    host_functions(&vm)?;
    install_assembler(&vm, None);
    vm.add_source_named(source, file)?;
    let tiering = Arc::new(dark_lang_mlir::tier::Tiering::start(
        runtime,
        source,
        dark_lang_mlir::tier::Policy {
            level,
            check: memory.check,
            ..Default::default()
        },
    )?);
    if eager {
        for (_, id) in tiering.functions().to_vec() {
            tiering.request(id);
        }
        tiering.wait_idle(std::time::Duration::from_secs(120));
    }
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    vm.set_osr_hook(Some(tiering.osr_hook()));
    let result = vm.call_traced(function, args).map_err(|e| {
        vm.set_leak_report(false);
        stopped(&vm, &e)
    })?;
    show(file, function, args, &result);
    Ok(memory.finish(&vm)?)
}
