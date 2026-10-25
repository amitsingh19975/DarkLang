use crate::lexer::tokens::IrTokenKind;
use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_diagnostics::emitter::Emitter;

use crate::old_parser::ir::{ids::FuncId, module::IrModule};

use super::{
    analysis::AnalysisManager,
    anchor::OpAnchor,
    context::PassContext,
    instrumentation::PassInstrumentation,
    op_ref::{OpRef, OpRefMut},
    pass::Pass,
    result::PassResult,
};

pub struct PassManager {
    root: OpPassManager,
    instrumentations: Vec<Box<dyn PassInstrumentation>>,
    ctx: PassContext,
}

pub struct OpPassManager {
    pub anchor: OpAnchor,
    entries: Vec<PassManagerEntry>,
}

enum PassManagerEntry {
    Pass(Box<dyn Pass>),
    Nested(OpPassManager),
}

/// Identifies which IR node a pass ran on — used to reconstruct `OpRef`
/// for post-pass instrumentation and analysis invalidation.
#[derive(Clone, Copy)]
enum RunTarget {
    Module,
    Function(FuncId),
}

// ── PassManager ────────────────────────────────────────────────────────────

impl PassManager {
    pub fn new(ctx: PassContext) -> Self {
        Self {
            root: OpPassManager {
                anchor: OpAnchor::Module,
                entries: vec![],
            },
            instrumentations: vec![],
            ctx,
        }
    }

    pub fn add_pass(&mut self, pass: impl Pass) -> &mut Self {
        self.root.add_pass(pass);
        self
    }

    pub fn add_pass_boxed(&mut self, pass: Box<dyn Pass>) -> &mut Self {
        self.root.entries.push(PassManagerEntry::Pass(pass));
        self
    }

    pub fn nest(&mut self, anchor: OpAnchor) -> &mut OpPassManager {
        self.root.nest(anchor)
    }

    /// Get mutable ref to the root `OpPassManager`.
    pub fn root_mut(&mut self) -> &mut OpPassManager {
        &mut self.root
    }

    pub fn add_instrumentation(&mut self, i: impl PassInstrumentation + 'static) -> &mut Self {
        self.instrumentations.push(Box::new(i));
        self
    }

    /// Per-pass timing statistics accumulated during `run`.
    pub fn stats(&self) -> &super::context::PassStatistics {
        &self.ctx.stats
    }

    pub fn run(&mut self, module: &mut IrModule) -> PassResult {
        // SAFETY: module.buf is source metadata — no pass ever mutates it.
        // Transmuting to 'static matches the pattern used in ir_converter.rs.
        let buf: &'static _ = unsafe { std::mem::transmute(&module.buf) };
        let converter = TokenDiagnosticConverter::<IrTokenKind>::new(buf);
        let emitter = Emitter::new(&self.ctx.consumer, &converter);
        let mut am = AnalysisManager::new();
        run_opm(
            &mut self.root,
            module,
            &mut am,
            &mut self.ctx,
            &emitter,
            &mut self.instrumentations,
        )
    }
}

// ── OpPassManager ──────────────────────────────────────────────────────────

impl OpPassManager {
    pub fn add_pass(&mut self, pass: impl Pass) -> &mut Self {
        self.entries.push(PassManagerEntry::Pass(Box::new(pass)));
        self
    }

    pub fn nest(&mut self, anchor: OpAnchor) -> &mut OpPassManager {
        // Find index of existing nested OPM with this anchor.
        let existing = self
            .entries
            .iter()
            .position(|e| matches!(e, PassManagerEntry::Nested(opm) if opm.anchor == anchor));
        if let Some(idx) = existing {
            let PassManagerEntry::Nested(opm) = &mut self.entries[idx] else {
                unreachable!()
            };
            return opm;
        }
        // Not found — push new.
        self.entries.push(PassManagerEntry::Nested(OpPassManager {
            anchor,
            entries: vec![],
        }));
        let idx = self.entries.len() - 1;
        let PassManagerEntry::Nested(opm) = &mut self.entries[idx] else {
            unreachable!()
        };
        opm
    }
}

// ── Execution ──────────────────────────────────────────────────────────────

fn run_opm(
    opm: &mut OpPassManager,
    module: &mut IrModule,
    am: &mut AnalysisManager,
    ctx: &mut PassContext,
    emitter: &Emitter<'_, TokenIndex>,
    instrumentations: &mut Vec<Box<dyn PassInstrumentation>>,
) -> PassResult {
    for entry in &mut opm.entries {
        match entry {
            PassManagerEntry::Pass(pass) => {
                let result =
                    dispatch_pass(pass.as_mut(), module, am, ctx, emitter, instrumentations);
                if result == PassResult::Failure {
                    return PassResult::Failure;
                }
            }
            PassManagerEntry::Nested(inner) => {
                let result = run_opm(inner, module, am, ctx, emitter, instrumentations);
                if result == PassResult::Failure {
                    return PassResult::Failure;
                }
            }
        }
    }
    PassResult::Success
}

fn dispatch_pass(
    pass: &mut dyn Pass,
    module: &mut IrModule,
    am: &mut AnalysisManager,
    ctx: &mut PassContext,
    emitter: &Emitter<'_, TokenIndex>,
    instrumentations: &mut Vec<Box<dyn PassInstrumentation>>,
) -> PassResult {
    // Module-level.
    if pass.matches(OpRef::Module(module)) {
        let result = run_one(
            pass,
            RunTarget::Module,
            module,
            am,
            ctx,
            emitter,
            instrumentations,
        );
        if result == PassResult::Failure {
            return PassResult::Failure;
        }
    }

    // Function-level — iterate over the func detail arena.
    for i in 0..module.funcs.len() {
        let fid = FuncId::new(i as i32);
        if pass.matches(OpRef::Function(module.func(fid), module)) {
            let result = run_one(
                pass,
                RunTarget::Function(fid),
                module,
                am,
                ctx,
                emitter,
                instrumentations,
            );
            if result == PassResult::Failure {
                return PassResult::Failure;
            }
        }
    }

    PassResult::Success
}

fn run_one(
    pass: &mut dyn Pass,
    target: RunTarget,
    module: &mut IrModule,
    am: &mut AnalysisManager,
    ctx: &mut PassContext,
    emitter: &Emitter<'_, TokenIndex>,
    instrumentations: &mut Vec<Box<dyn PassInstrumentation>>,
) -> PassResult {
    let name = pass.name();

    // Before-pass instrumentation — borrow module read-only.
    let before_ref = target_to_ref(target, module);
    for i in &mut *instrumentations {
        i.before_pass(name, before_ref, &ctx.ir_ctx);
    }

    // Run the pass.
    let start = std::time::Instant::now();
    let op_mut = target_to_mut(target, module);
    let result = pass.run(op_mut, am, ctx, emitter);
    ctx.stats.record(name, start.elapsed());

    // After-pass: invalidate analyses, notify instrumentations.
    let pres = pass.preserved_analyses();
    let after_ref = target_to_ref(target, module);
    am.invalidate(after_ref, &pres);
    for i in &mut *instrumentations {
        i.after_pass(name, after_ref, &ctx.ir_ctx, result);
    }

    result
}

fn target_to_ref<'a>(target: RunTarget, module: &'a IrModule) -> OpRef<'a> {
    match target {
        RunTarget::Module => OpRef::Module(module),
        RunTarget::Function(fid) => OpRef::Function(module.func(fid), module),
    }
}

fn target_to_mut<'a>(target: RunTarget, module: &'a mut IrModule) -> OpRefMut<'a> {
    match target {
        RunTarget::Module => OpRefMut::Module(module),
        RunTarget::Function(fid) => OpRefMut::Function(module, fid),
    }
}
