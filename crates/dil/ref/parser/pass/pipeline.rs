//! An ordered list of passes over the ops that match a target.

use crate::parser::pass::{pass::Pass, target::PassTarget};

pub enum Step {
    Pass(Box<dyn Pass>),
    /// Runs on the matching ops *inside* each target of the parent.
    Nested(Pipeline),
}

pub struct Pipeline {
    pub(crate) target: PassTarget,
    pub(crate) steps: Vec<Step>,
}

impl Pipeline {
    pub fn new(target: PassTarget) -> Self {
        Pipeline { target, steps: Vec::new() }
    }

    pub fn add(&mut self, pass: impl Pass) -> &mut Self {
        self.steps.push(Step::Pass(Box::new(pass)));
        self
    }

    /// Adds a pipeline for the ops inside each target, and returns it to fill.
    pub fn nest(&mut self, target: PassTarget) -> &mut Pipeline {
        self.steps.push(Step::Nested(Pipeline::new(target)));
        match self.steps.last_mut() {
            Some(Step::Nested(p)) => p,
            _ => unreachable!("a step was just added"),
        }
    }

    /// `pass-name`, `nest(func){a,b}` as text, for `--print-pipeline` and for instrumentation.
    pub fn describe(&self) -> String {
        todo!("print the steps in a form `Pipeline::parse` could read back")
    }

    /// Builds a pipeline from `"func(cse, dce), verify"`. The registry of pass names is
    /// `PassRegistry` (not part of this scaffold: add it when passes need to be named from the CLI).
    pub fn parse(_text: &str) -> Result<Pipeline, String> {
        todo!("textual pipelines, needs a PassRegistry: name -> constructor")
    }
}
