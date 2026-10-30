use crate::{
    instrument::{Instrumentation, PassEvent, PassStatus, Verdict},
    parser::ir::{context::Context, module::Module},
};

pub struct VerifyEachHook {
    verify: Box<dyn Fn(&Module, &Context) -> usize + Send + Sync>,
}

impl VerifyEachHook {
    pub fn new(verify: impl Fn(&Module, &Context) -> usize + Send + Sync + 'static) -> Self {
        VerifyEachHook {
            verify: Box::new(verify),
        }
    }
}

impl Instrumentation for VerifyEachHook {
    fn needs_whole_module(&self) -> bool {
        true
    }

    fn after_pass(&self, e: &PassEvent<'_>) -> Verdict {
        if e.status != PassStatus::Changed {
            return Verdict::Continue;
        }

        if (self.verify)(e.module, e.ctx) == 0 {
            Verdict::Continue
        } else {
            // the verifier reported the errors; add which pass broke the IR
            eprintln!("error: pass `{}` produced invalid IR", e.pass);
            Verdict::Stop
        }
    }
}
