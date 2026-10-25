use std::{sync::Arc, time::Instant};

use dark_lang_diagnostics::{code_registry::DiagnosticCodeRegistry, consumer::Consumer};

use crate::parser::{
    ir::{context::Context, ids::OpId, module::Module},
    pass::{
        analysis::AnalysisManager,
        instrumentation::{PassEvent, PassInstrumentation, PassStatus},
        pass::PassResult,
        pipeline::{Pipeline, PipelineStep},
        session::PassSession,
        target::PassTarget,
    },
};

pub struct PassManager {
    root: Pipeline,
    instrumentation: Vec<Box<dyn PassInstrumentation>>,
}

impl PassManager {
    pub fn new() -> Self {
        Self {
            root: Pipeline::new(PassTarget::Module),
            instrumentation: Vec::new(),
        }
    }

    pub fn add_instrumentation(&mut self, hook: impl PassInstrumentation) -> &mut Self {
        self.instrumentation.push(Box::new(hook));
        self
    }

    pub fn add_pass(&mut self, pass: impl super::pass::Pass) -> &mut Self {
        self.root.add_pass(pass);
        self
    }

    pub fn nest(&mut self, target: PassTarget) -> &mut Pipeline {
        self.root.nest(target)
    }

    pub fn run(
        &mut self,
        ctx: Arc<Context>,
        module: &mut Module,
        consumer: Arc<dyn Consumer>,
        diagnostic_codes: Arc<DiagnosticCodeRegistry>,
    ) -> PassResult {
        // Analysis keys contain arena IDs, which are unique only within one
        // module. A fresh manager per run prevents cache entries crossing the
        // module boundary when this PassManager is reused.
        let mut analyses = AnalysisManager::default();
        let root_op = module.root;
        let result = run_pipeline(
            &ctx,
            &mut self.root,
            module,
            &mut analyses,
            &consumer,
            &diagnostic_codes,
            &mut self.instrumentation,
            root_op,
        );
        for hook in &mut self.instrumentation {
            hook.finish();
        }
        result
    }
}

impl Default for PassManager {
    fn default() -> Self {
        Self::new()
    }
}

fn run_pipeline(
    ctx: &Context,
    pipeline: &mut Pipeline,
    module: &mut Module,
    analyses: &mut AnalysisManager,
    consumer: &Arc<dyn Consumer>,
    diagnostic_codes: &Arc<DiagnosticCodeRegistry>,
    instrumentation: &mut [Box<dyn PassInstrumentation>],
    search_root: OpId,
) -> PassResult {
    let targets = collect_targets(module, search_root, &pipeline.target);

    for target in targets {
        if !module.ops.contains(target) {
            continue;
        }

        for step in &mut pipeline.steps {
            if !module.ops.contains(target) {
                break;
            }

            match step {
                PipelineStep::Pass(pass) => run_pass(
                    ctx,
                    pass.as_mut(),
                    target,
                    module,
                    analyses,
                    consumer,
                    diagnostic_codes,
                    instrumentation,
                )?,
                PipelineStep::Nested(child) => run_pipeline(
                    ctx,
                    child,
                    module,
                    analyses,
                    consumer,
                    diagnostic_codes,
                    instrumentation,
                    target,
                )?,
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_pass(
    ctx: &Context,
    pass: &mut dyn super::pass::Pass,
    target: OpId,
    module: &mut Module,
    analyses: &mut AnalysisManager,
    consumer: &Arc<dyn Consumer>,
    diagnostic_codes: &Arc<DiagnosticCodeRegistry>,
    instrumentation: &mut [Box<dyn PassInstrumentation>],
) -> PassResult {
    // The invalidation scope and timing are captured lazily inside the session
    // only when something actually observes them, so an un-instrumented run of a
    // pass that touches no analyses does no bookkeeping at all.
    let instrumented = !instrumentation.is_empty();
    for hook in &mut *instrumentation {
        hook.before_pass(pass.name(), target);
    }

    let start = instrumented.then(Instant::now);
    let (result, changes) = {
        let mut session =
            PassSession::new(ctx, module, analyses, consumer, diagnostic_codes, target);
        let result = pass.run(target, &mut session);
        session.finish();
        (result, session.changes())
    };

    if !instrumented {
        return result;
    }

    let status = match (&result, !changes.is_empty()) {
        (Err(_), _) => PassStatus::Failed,
        (Ok(_), true) => PassStatus::Changed,
        (Ok(_), false) => PassStatus::Unchanged,
    };

    let event = PassEvent {
        pass: pass.name(),
        target,
        status,
        duration: start.map(|start| start.elapsed()).unwrap_or_default(),
    };

    for hook in &mut *instrumentation {
        hook.after_pass(event);
    }

    result
}

fn collect_targets(module: &Module, root: OpId, target: &PassTarget) -> Vec<OpId> {
    fn visit(module: &Module, op: OpId, target: &PassTarget, found: &mut Vec<OpId>) {
        if target.matches(module, op) {
            found.push(op);
        }

        for &region in &module.op(op).regions {
            for &block in &module.region(region).blocks {
                for child in module.block_ops(block) {
                    visit(module, child, target, found);
                }
            }
        }
    }

    let mut found = vec![];
    if module.ops.contains(root) {
        visit(module, root, target, &mut found);
    }

    found
}
