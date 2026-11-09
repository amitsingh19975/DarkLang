//! A differential run: the same program in the VM and in the JIT, with every scalar it computes reported, to find the first value on which the two
//! disagree. The program is instrumented once (`trace-values`: after each op that makes a scalar, a call of `@__internal_dark_trace(site, bits)`), and
//! the instrumented IR runs in both, so the two streams of `(site, value)` pairs line up and the first difference is where one of them is wrong.
//!
//! The VM interprets the IR lowered for it; the JIT compiles what MLIR makes of the same IR. A bug in one lowering, in a dialect's VM
//! semantics, or in LLVM's code shows up as a difference between the two.

use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

use dark_lang_common::runtime::Runtime;
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_dil::{
    parser::{
        ir::dumper::Writer,
        pass::{PassManager, PassRegistry, Pipeline},
        passes::{
            register_standard,
            trace::{TRACER, TraceSite, trace_values},
        },
    },
    vm::{Value, Vm},
};

use crate::{
    frontend,
    orc::OrcJit,
    tier::{Outcome, Policy, Tiering},
};

/// What one side did.
pub struct Run {
    pub result: Result<Value, String>,
    /// `(site, bits)` in the order they happened.
    pub trace: Vec<(u64, u64)>,
    /// The same, one stream for each thread that ran the program's code, in the order the threads first reported (a program with several threads
    /// has no one order of values: only each thread's own order means something).
    pub threads: Vec<Vec<(u64, u64)>>,
}

/// The first place the two runs differ.
pub struct Divergence {
    /// Position in the streams (of thread `thread`, when the program ran on several).
    pub at: usize,
    /// The thread, numbered in the order the threads first reported (`None` for a program on one thread).
    pub thread: Option<usize>,
    /// Which value: the function, its name and type. `None` if the id is not in the table.
    pub site: Option<TraceSite>,
    /// What each side reported there (`None`: that side's stream ended).
    pub vm: Option<(u64, u64)>,
    pub jit: Option<(u64, u64)>,
}

pub struct Report {
    pub sites: Vec<TraceSite>,
    pub vm: Run,
    pub jit: Run,
    /// The instrumented program that both ran (IR text).
    pub program: String,
    pub divergence: Option<Divergence>,
    /// Things to know about how far to trust the comparison.
    pub notes: Vec<String>,
}

/// Where the values of a run go: all of them, and a stream for each thread.
#[derive(Default)]
struct Sink {
    all: Vec<(u64, u64)>,
    by_thread: Vec<(std::thread::ThreadId, Vec<(u64, u64)>)>,
}

impl Sink {
    fn push(&mut self, site: u64, bits: u64) {
        self.all.push((site, bits));
        let me = std::thread::current().id();
        match self.by_thread.iter_mut().find(|(t, _)| *t == me) {
            Some((_, stream)) => stream.push((site, bits)),
            None => self.by_thread.push((me, vec![(site, bits)])),
        }
    }

    fn finish(&mut self) -> (Vec<(u64, u64)>, Vec<Vec<(u64, u64)>>) {
        let sink = std::mem::take(self);
        (
            sink.all,
            sink.by_thread.into_iter().map(|(_, s)| s).collect(),
        )
    }
}

static JIT_TRACE: Mutex<Sink> = Mutex::new(Sink {
    all: Vec::new(),
    by_thread: Vec::new(),
});

/// What native code calls for each value (`func.func private @__internal_dark_trace(i64, i64) -> i64`).
extern "C" fn native_trace(site: i64, bits: i64) -> i64 {
    JIT_TRACE
        .lock()
        .expect("not poisoned")
        .push(site as u64, bits as u64);
    bits
}

/// The program with a call of the tracer after each scalar, as text, and the table of what each site is.
pub fn instrument(source: &str) -> Result<(String, Vec<TraceSite>), String> {
    // (a name that starts with `__` is written in quotes)
    let declared = format!("func.func private @\"{TRACER}\"(i64, i64) -> i64\n{source}");
    let mut compiled = frontend::compile(&declared)?;
    let sites = Arc::new(Mutex::new(Vec::new()));
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let table = sites.clone();
    registry.register("trace-values", move || trace_values(table.clone()));
    let pipeline = Pipeline::parse("trace-values", &registry).map_err(|e| format!("{e}"))?;
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline);
    manager
        .run(&compiled.ctx, &mut compiled.module, &consumer, &codes)
        .map_err(|_| capture.take())?;
    let mut text = String::new();
    Writer::new(&mut text)
        .write_module(&compiled.ctx, &compiled.module)
        .map_err(|e| e.to_string())?;
    let sites = sites.lock().expect("not poisoned").clone();
    Ok((text, sites))
}

/// What a caller does to each VM before the program is added: the host functions the program calls (`log`, stack probes...).
pub type Setup<'a> = &'a dyn Fn(&Vm) -> Result<(), String>;

fn interpreted(
    program: &str,
    function: &str,
    args: &[Value],
    setup: Setup<'_>,
) -> Result<Run, String> {
    let sink = Arc::new(Mutex::new(Sink::default()));
    let vm = Vm::new();
    setup(&vm)?;
    let out = sink.clone();
    vm.add_host_function(TRACER, move |a| {
        out.lock()
            .expect("not poisoned")
            .push(a[0].int()? as u64, a[1].int()? as u64);
        Ok(a[1].clone())
    })?;
    vm.add_source(program)?;
    let result = vm.call(function, args);
    let (trace, threads) = sink.lock().expect("not poisoned").finish();
    Ok(Run {
        result,
        trace,
        threads,
    })
}

fn compiled_natively(
    program: &str,
    function: &str,
    args: &[Value],
    level: u8,
    setup: Setup<'_>,
) -> Result<Run, String> {
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    setup(&vm)?;
    // where the VM calls the tracer for a function that stays in it (a callee the JIT could not take)
    vm.add_host_function(TRACER, |a| {
        JIT_TRACE
            .lock()
            .expect("not poisoned")
            .push(a[0].int()? as u64, a[1].int()? as u64);
        Ok(a[1].clone())
    })?;
    vm.add_source(program)?;
    let orc = Arc::new(OrcJit::new()?);
    orc.define(TRACER, native_trace as *const () as usize)?;
    let tiering = Arc::new(Tiering::start_with(
        runtime,
        Some(orc),
        program,
        Policy {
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
    match tiering.outcome(id) {
        Some(Outcome::Native) => {}
        other => {
            return Err(format!(
                "`{function}` was not compiled by the JIT: {other:?}"
            ));
        }
    }
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    // (the native tracer writes to one sink for the whole process: two comparisons running at once would write into each other's)
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    *JIT_TRACE.lock().expect("not poisoned") = Sink::default();
    let result = vm.call(function, args);
    let (trace, threads) = JIT_TRACE.lock().expect("not poisoned").finish();
    Ok(Run {
        result,
        trace,
        threads,
    })
}

/// Runs `function(args)` of `source` in the VM and in the JIT (optimization `level`, 0 to 3) and compares what they computed.
pub fn compare(source: &str, function: &str, args: &[Value], level: u8) -> Result<Report, String> {
    compare_within(source, function, args, level, 0)
}

fn nothing(_: &Vm) -> Result<(), String> {
    Ok(())
}

/// [`compare`], where two floats within `ulps` units in the last place count as the same (the VM rounds `math` functions correctly and libm
/// does not always: a real bug is a difference that is not just that).
pub fn compare_within(
    source: &str,
    function: &str,
    args: &[Value],
    level: u8,
    ulps: u64,
) -> Result<Report, String> {
    compare_with(source, function, args, level, ulps, &nothing)
}

/// What a comparison is told.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// The LLVM optimization level (0 to 3) of the native code.
    pub level: u8,
    /// Floats within this many units in the last place count as equal.
    pub ulps: u64,
    /// Values (by name, without the `%`) that are not compared: handles, addresses and timings, which differ from run to run for no reason.
    pub ignore: Vec<String>,
}

/// [`compare_within`] for a program that calls host functions: `setup` adds them to each VM (the interpreted run and the one the JIT runs under).
pub fn compare_with(
    source: &str,
    function: &str,
    args: &[Value],
    level: u8,
    ulps: u64,
    setup: Setup<'_>,
) -> Result<Report, String> {
    compare_options(
        source,
        function,
        args,
        &Options {
            level,
            ulps,
            ignore: Vec::new(),
        },
        setup,
    )
}

/// The sites whose values differ between two runs of the same interpreted program: they depend on the run (thread handles, addresses), not on
/// what executes it, so a difference there says nothing.
fn unstable_sites(a: &Run, b: &Run) -> HashSet<u64> {
    let mut out = HashSet::new();
    let mut note = |x: &[(u64, u64)], y: &[(u64, u64)]| {
        for i in 0..x.len().min(y.len()) {
            if x[i] != y[i] {
                out.insert(x[i].0);
                out.insert(y[i].0);
            }
        }
    };
    if a.threads.len() <= 1 && b.threads.len() <= 1 {
        note(&a.trace, &b.trace);
    } else {
        for t in 0..a.threads.len().min(b.threads.len()) {
            note(&a.threads[t], &b.threads[t]);
        }
    }
    out
}

/// [`compare_with`] with every option.
pub fn compare_options(
    source: &str,
    function: &str,
    args: &[Value],
    options: &Options,
    setup: Setup<'_>,
) -> Result<Report, String> {
    let (program, sites) = instrument(source)?;
    let vm = interpreted(&program, function, args, setup)?;
    let jit = compiled_natively(&program, function, args, options.level, setup)?;
    let mut notes = Vec::new();
    let mut ignored: HashSet<u64> = sites
        .iter()
        .filter(|s| {
            options
                .ignore
                .iter()
                .any(|n| s.value.trim_start_matches('%') == n.trim_start_matches('%'))
        })
        .map(|s| s.id)
        .collect();
    let several = vm.threads.len() > 1 || jit.threads.len() > 1;
    if several {
        // a second run of the VM tells which values are the run's own (a thread handle is different each time)
        let again = interpreted(&program, function, args, setup)?;
        let noise = unstable_sites(&vm, &again);
        if !noise.is_empty() {
            let mut names: Vec<String> = noise
                .iter()
                .filter_map(|id| sites.iter().find(|s| s.id == *id))
                .map(|s| format!("@{} {}", s.function, s.value))
                .collect();
            names.sort();
            names.dedup();
            notes.push(format!("{} sites differ between two runs of the VM itself (thread handles, addresses, timings) and are not compared: {}", names.len(), names.join(", ")));
        }
        ignored.extend(noise);
        notes.push(format!(
            "the program ran on several threads ({} in the VM, {} in the JIT): each thread's stream is compared with the stream of the thread that reported in the same position, and the order between threads is not compared",
            vm.threads.len(),
            jit.threads.len()
        ));
    }
    let divergence = if !several {
        first_difference_ignoring(&vm.trace, &jit.trace, &sites, options.ulps, &ignored)
    } else {
        // the threads of the two runs start in no fixed order: a thread of the JIT run is the one that reported the same first value (the
        // argument it was started with, usually), else the next one left
        let empty = Vec::new();
        let mut taken = vec![false; jit.threads.len()];
        let mut pairs: Vec<(usize, Option<usize>)> = Vec::new();
        for (i, mine) in vm.threads.iter().enumerate() {
            let same_start = (0..jit.threads.len())
                .find(|&j| !taken[j] && jit.threads[j].first() == mine.first());
            let chosen = same_start.or_else(|| (0..jit.threads.len()).find(|&j| !taken[j]));
            if let Some(j) = chosen {
                taken[j] = true;
            }
            pairs.push((i, chosen));
        }
        let rest: Vec<usize> = (0..jit.threads.len()).filter(|j| !taken[*j]).collect();
        let mut found = pairs.iter().find_map(|&(i, j)| {
            let theirs = j.map(|j| &jit.threads[j]).unwrap_or(&empty);
            first_difference_ignoring(&vm.threads[i], theirs, &sites, options.ulps, &ignored).map(
                |d| Divergence {
                    thread: Some(i),
                    ..d
                },
            )
        });
        // a thread only the JIT run had
        if found.is_none() {
            found = rest.first().and_then(|&j| {
                first_difference_ignoring(&empty, &jit.threads[j], &sites, options.ulps, &ignored)
                    .map(|d| Divergence {
                        thread: Some(vm.threads.len() + j),
                        ..d
                    })
            });
        }
        found
    };
    Ok(Report {
        sites,
        vm,
        jit,
        program,
        divergence,
        notes,
    })
}

/// The first position at which two streams differ (one that ends early differs from one that goes on).
pub fn first_difference(
    vm: &[(u64, u64)],
    jit: &[(u64, u64)],
    sites: &[TraceSite],
) -> Option<Divergence> {
    first_difference_within(vm, jit, sites, 0)
}

/// How far apart two floats are in units in the last place (`u64::MAX` for a NaN against a number).
fn ulps_apart(a: f64, b: f64) -> u64 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    // map the bit patterns to a line of integers in the order of the numbers
    let line = |x: f64| {
        let bits = x.to_bits() as i64;
        if bits < 0 { i64::MIN - bits } else { bits }
    };
    line(a).abs_diff(line(b))
}

/// [`first_difference`] where floats within `ulps` of each other (in the unit of their own type: an `f32` is compared as a single) are equal.
pub fn first_difference_within(
    vm: &[(u64, u64)],
    jit: &[(u64, u64)],
    sites: &[TraceSite],
    ulps: u64,
) -> Option<Divergence> {
    first_difference_ignoring(vm, jit, sites, ulps, &HashSet::new())
}

/// [`first_difference_within`] where the values of the sites in `ignored` are not compared.
pub fn first_difference_ignoring(
    vm: &[(u64, u64)],
    jit: &[(u64, u64)],
    sites: &[TraceSite],
    ulps: u64,
    ignored: &HashSet<u64>,
) -> Option<Divergence> {
    let same = |a: Option<&(u64, u64)>, b: Option<&(u64, u64)>| match (a, b) {
        (Some(x), Some(y)) if x == y => true,
        (Some(x), Some(y)) if x.0 == y.0 && ignored.contains(&x.0) => true,
        (Some(x), Some(y)) if ulps > 0 && x.0 == y.0 => {
            match sites.iter().find(|s| s.id == x.0).map(|s| s.ty.as_str()) {
                Some("f64") => ulps_apart(f64::from_bits(x.1), f64::from_bits(y.1)) <= ulps,
                Some("f32") => {
                    ulps_apart(
                        f64::from_bits(x.1) as f32 as f64,
                        f64::from_bits(y.1) as f32 as f64,
                    ) <= ulps << 29
                }
                _ => false,
            }
        }
        _ => false,
    };
    (0..vm.len().max(jit.len()))
        .find(|&i| !same(vm.get(i), jit.get(i)))
        .map(|at| {
            let id = vm.get(at).or(jit.get(at)).map(|(id, _)| *id);
            Divergence {
                at,
                thread: None,
                site: id.and_then(|id| sites.iter().find(|s| s.id == id).cloned()),
                vm: vm.get(at).copied(),
                jit: jit.get(at).copied(),
            }
        })
}

/// A value as the trace holds it: for an `f32`/`f64` the bits are the float, for the rest an integer.
pub fn show_bits(site: Option<&TraceSite>, bits: u64) -> String {
    match site.map(|s| s.ty.as_str()) {
        Some("f64") | Some("f32") => format!("{} (bits {bits:#x})", f64::from_bits(bits)),
        Some(ty) if ty.starts_with('i') && ty != "i64" => format!("{bits} ({bits:#x})"),
        _ => format!("{} ({:#x})", bits as i64, bits),
    }
}

/// A hint for a difference that looks like two addresses or handles (large integers of an `i64`): those differ from run to run for no reason, and
/// the way to leave them out is `ignore`.
pub fn address_hint(d: &Divergence) -> Option<String> {
    let site = d.site.as_ref()?;
    let (vm, jit) = (d.vm?.1, d.jit?.1);
    (site.ty == "i64" && vm > 0xFFFF_FFFF && jit > 0xFFFF_FFFF).then(|| {
        format!("both values look like addresses or handles, which differ from run to run for no reason: leave them out with `--ignore {}` (the console's `diff` takes the same names after `ignore`)", site.value.trim_start_matches('%'))
    })
}
