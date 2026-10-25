use std::sync::Arc;
use std::{
    collections::HashMap,
    path::PathBuf,
    time::{Duration, Instant},
};

use super::{op_ref::OpRef, result::PassResult};
use crate::old_parser::ir::context::Context;

pub trait PassInstrumentation: 'static {
    fn before_pass(&mut self, _name: &str, _op: OpRef<'_>, _ctx: &Arc<Context>) {}
    fn after_pass(
        &mut self,
        _name: &str,
        _op: OpRef<'_>,
        _ctx: &Arc<Context>,
        _result: PassResult,
    ) {
    }
    fn before_analysis(&mut self, _name: &str, _op: OpRef<'_>, _ctx: &Arc<Context>) {}
    fn after_analysis(&mut self, _name: &str, _op: OpRef<'_>, _ctx: &Arc<Context>) {}
}

// ── Built-in instrumentations ──────────────────────────────────────────────

/// Records wall-clock time spent in each pass.
pub struct TimingInstrumentation {
    timings: HashMap<String, Duration>,
    current: Option<(&'static str, Instant)>,
}

impl TimingInstrumentation {
    pub fn new() -> Self {
        Self {
            timings: HashMap::new(),
            current: None,
        }
    }

    pub fn report(&self) -> &HashMap<String, Duration> {
        &self.timings
    }
}

impl Default for TimingInstrumentation {
    fn default() -> Self {
        Self::new()
    }
}

impl PassInstrumentation for TimingInstrumentation {
    fn before_pass(&mut self, name: &str, _op: OpRef<'_>, _ctx: &Arc<Context>) {
        self.current = Some((unsafe { &*(name as *const str) }, Instant::now()));
    }

    fn after_pass(&mut self, name: &str, _op: OpRef<'_>, _ctx: &Arc<Context>, _result: PassResult) {
        if let Some((_, start)) = self.current.take() {
            *self.timings.entry(name.to_owned()).or_default() += start.elapsed();
        }
    }
}

/// Dumps IR to stderr after each pass (for debugging pipeline).
pub struct IrPrintInstrumentation {
    pub after_each: bool,
}

impl PassInstrumentation for IrPrintInstrumentation {
    fn after_pass(&mut self, name: &str, op: OpRef<'_>, ctx: &Arc<Context>, result: PassResult) {
        if !self.after_each {
            return;
        }
        use crate::old_parser::ir::dumper::IrFunctionDisplay;
        eprintln!("=== after pass '{}' ({:?}) ===", name, result);
        match op {
            OpRef::Function(func, module) => {
                eprintln!("{}", IrFunctionDisplay { func, module, ctx });
            }
            OpRef::Module(module) => {
                use crate::old_parser::ir::dumper::IrModuleDisplay;
                eprintln!(
                    "{}",
                    IrModuleDisplay {
                        module,
                        ctx,
                        show_types: true,
                        show_vm_bytecode: false
                    }
                );
            }
            OpRef::Op(_, module) => {
                use crate::old_parser::ir::dumper::IrModuleDisplay;
                eprintln!(
                    "{}",
                    IrModuleDisplay {
                        module,
                        ctx,
                        show_types: true,
                        show_vm_bytecode: false
                    }
                );
            }
        }
    }
}

/// Records which pass caused a crash for bisection.
pub struct CrashReproducer {
    pub path: PathBuf,
    pub last_pass: Option<String>,
}

impl CrashReproducer {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            last_pass: None,
        }
    }
}

impl PassInstrumentation for CrashReproducer {
    fn before_pass(&mut self, name: &str, _op: OpRef<'_>, _ctx: &Arc<Context>) {
        self.last_pass = Some(name.to_owned());
    }
}
