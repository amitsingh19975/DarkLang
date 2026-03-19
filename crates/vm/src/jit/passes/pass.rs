use std::{cell::RefCell, sync::Arc};

use crate::jit::{
    func_analysis::FuncAnalysis,
    func_id::FuncId,
    hir::{BlockId, HirId, HirModule},
};

// =============================================================================
// MARK: PassContext — truly read-only, shared across all passes and functions
// =============================================================================

pub struct PassContext<'m> {
    pub module: Arc<RefCell<HirModule<'m>>>,
    // pub target: &'m TargetSpec,
    pub opt_level: OptLevel,
    pub fast_math: bool,
}

// =============================================================================
// MARK: FuncPass / ModulePass — analysis is now a separate mutable argument
// =============================================================================

pub trait FuncPass {
    fn name(&self) -> &'static str;

    /// `analysis` is per-function and reset before each function runs.
    /// Passes call `analysis.dom_tree(func)` etc. to get cached results,
    /// and call `analysis.on_*` methods when they mutate the IR.
    fn run(&mut self, fid: FuncId, analysis: &mut FuncAnalysis, ctx: &PassContext) -> PassResult;
}

pub trait ModulePass {
    fn name(&self) -> &'static str;
    fn run(&mut self, module: &mut HirModule, ctx: &PassContext) -> PassResult;
}

// =============================================================================
// MARK: PassResult / PassError — unchanged
// =============================================================================

#[derive(Debug, Default)]
pub struct PassResult {
    pub changed: bool,
    pub errors: Vec<PassError>,
}

impl PassResult {
    pub fn ok() -> Self {
        Self {
            changed: false,
            errors: Vec::new(),
        }
    }
    pub fn changed() -> Self {
        Self {
            changed: true,
            errors: Vec::new(),
        }
    }
}

#[derive(Debug)]
pub struct PassError {
    pub pass: &'static str,
    pub msg: String,
    pub node: Option<HirId>,
    pub block: Option<BlockId>,
}

// =============================================================================
// MARK: OptLevel
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum OptLevel {
    Debug,   // O0 — no opts, max debuggability
    Basic,   // O1 — inlining + simple opts
    Release, // O2 — full opts
}

// =============================================================================
// MARK: PassManager
// =============================================================================

pub struct PassManager<'m> {
    func_passes: Vec<Box<dyn FuncPass>>,
    module_passes: Vec<Box<dyn ModulePass>>,
    ctx: PassContext<'m>,
}

impl<'m> PassManager<'m> {
    pub fn new(module: Arc<RefCell<HirModule<'m>>>, opt_level: OptLevel) -> Self {
        Self {
            func_passes: Vec::new(),
            module_passes: Vec::new(),
            ctx: PassContext {
                module,
                opt_level,
                fast_math: false,
            },
        }
    }

    pub fn set_fast_math(&mut self, f: bool) {
        self.ctx.fast_math = f;
    }

    pub fn add_func_pass(&mut self, p: impl FuncPass + 'static) -> &mut Self {
        self.func_passes.push(Box::new(p));
        self
    }

    pub fn add_module_pass(&mut self, p: impl ModulePass + 'static) -> &mut Self {
        self.module_passes.push(Box::new(p));
        self
    }

    pub fn run(&mut self, hir: &mut HirModule) -> Vec<PassError> {
        let mut errors = Vec::new();

        for i in 0..hir.funcs.len() {
            let fid = FuncId::new(i as i32);
            // Fresh analysis cache per function — nothing carries over.
            let mut analysis = FuncAnalysis::new();

            for pass in &mut self.func_passes {
                let result = pass.run(fid, &mut analysis, &self.ctx);

                // If the pass mutated the IR, it should have called the
                // appropriate analysis.on_*() methods itself.  We only
                // need to check the changed flag to decide whether to
                // reset the whole cache as a safety net for passes that
                // forget to call on_*().
                if result.changed {
                    // Passes are responsible for fine-grained invalidation.
                    // If a pass returned changed=true but didn't call any
                    // on_* method, dom_tree may be stale.  The verify pass
                    // (always first) will catch structural errors.
                }

                errors.extend(result.errors);
            }
        }

        for pass in &mut self.module_passes {
            let result = pass.run(hir, &self.ctx);
            errors.extend(result.errors);
        }

        errors
    }
}
