//! A differential run: the same program in the VM and in the JIT, with every scalar it computes reported, to find the first value on which the two
//! disagree. The program is instrumented once (`trace-values`: after each op that makes a scalar, a call of `@dark_trace(site, bits)`), and
//! the instrumented IR runs in both, so the two streams of `(site, value)` pairs line up and the first difference is where one of them is wrong.
//!
//! The VM interprets the IR lowered for it; the JIT compiles what MLIR makes of the same IR. A bug in one lowering, in a dialect's VM
//! semantics, or in LLVM's code shows up as a difference between the two.

use std::sync::{Arc, Mutex};

use dark_lang_common::runtime::Runtime;
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_dil::{
    parser::{
        ir::dumper::Writer,
        pass::{PassManager, PassRegistry, Pipeline},
        passes::{register_standard, trace::{TRACER, TraceSite, trace_values}},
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
}

/// The first place the two runs differ.
pub struct Divergence {
    /// Position in the streams.
    pub at: usize,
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
}

static JIT_TRACE: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// What native code calls for each value (`func.func private @dark_trace(i64, i64) -> i64`).
extern "C" fn native_trace(site: i64, bits: i64) -> i64 {
    JIT_TRACE.lock().expect("not poisoned").push((site as u64, bits as u64));
    bits
}

/// The program with a call of the tracer after each scalar, as text, and the table of what each site is.
pub fn instrument(source: &str) -> Result<(String, Vec<TraceSite>), String> {
    let declared = format!("func.func private @{TRACER}(i64, i64) -> i64\n{source}");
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
    manager.run(&compiled.ctx, &mut compiled.module, &consumer, &codes).map_err(|_| capture.take())?;
    let mut text = String::new();
    Writer::new(&mut text).write_module(&compiled.ctx, &compiled.module).map_err(|e| e.to_string())?;
    let sites = sites.lock().expect("not poisoned").clone();
    Ok((text, sites))
}

fn interpreted(program: &str, function: &str, args: &[Value]) -> Result<Run, String> {
    let trace = Arc::new(Mutex::new(Vec::new()));
    let vm = Vm::new();
    let sink = trace.clone();
    vm.add_host_function(TRACER, move |a| {
        sink.lock().expect("not poisoned").push((a[0].int()? as u64, a[1].int()? as u64));
        Ok(a[1].clone())
    })?;
    vm.add_source(program, None)?;
    let result = vm.call(function, args);
    let trace = std::mem::take(&mut *trace.lock().expect("not poisoned"));
    Ok(Run { result, trace })
}

fn compiled_natively(program: &str, function: &str, args: &[Value], level: u8) -> Result<Run, String> {
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    // where the VM calls the tracer for a function that stays in it (a callee the JIT could not take)
    vm.add_host_function(TRACER, |a| {
        JIT_TRACE.lock().expect("not poisoned").push((a[0].int()? as u64, a[1].int()? as u64));
        Ok(a[1].clone())
    })?;
    vm.add_source(program, None)?;
    let orc = Arc::new(OrcJit::new()?);
    orc.define(TRACER, native_trace as usize)?;
    let tiering = Arc::new(Tiering::start_with(runtime, Some(orc), program, Policy { threshold: 1, level })?);
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(120));
    let id = vm.function_id(function).ok_or_else(|| format!("no function `{function}`"))?;
    match tiering.outcome(id) {
        Some(Outcome::Native) => {}
        other => return Err(format!("`{function}` was not compiled by the JIT: {other:?}")),
    }
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    JIT_TRACE.lock().expect("not poisoned").clear();
    let result = vm.call(function, args);
    let trace = std::mem::take(&mut *JIT_TRACE.lock().expect("not poisoned"));
    Ok(Run { result, trace })
}

/// Runs `function(args)` of `source` in the VM and in the JIT (optimization `level`, 0 to 3) and compares what they computed.
pub fn compare(source: &str, function: &str, args: &[Value], level: u8) -> Result<Report, String> {
    compare_within(source, function, args, level, 0)
}

/// [`compare`], where two floats within `ulps` units in the last place count as the same (the VM rounds `math` functions correctly and libm
/// does not always: a real bug is a difference that is not just that).
pub fn compare_within(source: &str, function: &str, args: &[Value], level: u8, ulps: u64) -> Result<Report, String> {
    let (program, sites) = instrument(source)?;
    let vm = interpreted(&program, function, args)?;
    let jit = compiled_natively(&program, function, args, level)?;
    let divergence = first_difference_within(&vm.trace, &jit.trace, &sites, ulps);
    Ok(Report { sites, vm, jit, program, divergence })
}

/// The first position at which two streams differ (one that ends early differs from one that goes on).
pub fn first_difference(vm: &[(u64, u64)], jit: &[(u64, u64)], sites: &[TraceSite]) -> Option<Divergence> {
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
pub fn first_difference_within(vm: &[(u64, u64)], jit: &[(u64, u64)], sites: &[TraceSite], ulps: u64) -> Option<Divergence> {
    let same = |a: Option<&(u64, u64)>, b: Option<&(u64, u64)>| match (a, b) {
        (Some(x), Some(y)) if x == y => true,
        (Some(x), Some(y)) if ulps > 0 && x.0 == y.0 => match sites.iter().find(|s| s.id == x.0).map(|s| s.ty.as_str()) {
            Some("f64") => ulps_apart(f64::from_bits(x.1), f64::from_bits(y.1)) <= ulps,
            Some("f32") => ulps_apart(f64::from_bits(x.1) as f32 as f64, f64::from_bits(y.1) as f32 as f64) <= ulps << 29,
            _ => false,
        },
        _ => false,
    };
    (0..vm.len().max(jit.len())).find(|&i| !same(vm.get(i), jit.get(i))).map(|at| {
        let id = vm.get(at).or(jit.get(at)).map(|(id, _)| *id);
        Divergence { at, site: id.and_then(|id| sites.iter().find(|s| s.id == id).cloned()), vm: vm.get(at).copied(), jit: jit.get(at).copied() }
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
