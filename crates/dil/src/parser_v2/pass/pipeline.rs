use crate::parser::pass::{pass::Pass, target::PassTarget};

pub enum PipelineStep {
    Pass(Box<dyn Pass>),
    Nested(Pipeline),
}

/// An ordered list of passes for every operation matching `target`.
/// Nested pipelines search only within their parent target's subtree.
pub struct Pipeline {
    pub(crate) target: PassTarget,
    pub(crate) steps: Vec<PipelineStep>,
}

impl Pipeline {
    pub fn new(target: PassTarget) -> Self {
        Self {
            target,
            steps: Vec::new(),
        }
    }

    pub fn add_pass(&mut self, pass: impl Pass) -> &mut Self {
        self.steps.push(PipelineStep::Pass(Box::new(pass)));
        self
    }

    pub fn nest(&mut self, target: PassTarget) -> &mut Pipeline {
        self.steps.push(PipelineStep::Nested(Pipeline::new(target)));
        match self.steps.last_mut().expect("pipeline step was just added") {
            PipelineStep::Nested(pipeline) => pipeline,
            PipelineStep::Pass(_) => unreachable!(),
        }
    }
}
