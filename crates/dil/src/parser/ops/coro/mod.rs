use crate::parser::op::{IrDialect, MatchRule, OpFlags};

pub mod cst_parser;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CoroDialect;

impl IrDialect for CoroDialect {
    fn name(&self) -> &'static str {
        "coro"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("coro.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            // == Lifecycle
            "coro.begin", // allocate coroutine frame (+ stack if stackful)
            "coro.end",   // mark coroutine as done, perform final suspend
            // == Suspension
            "coro.suspend",  // suspend and return to resumer
            "coro.resume",   // resume a suspended coroutine
            "coro.transfer", // stackful only: direct coroutine-to-coroutine switch
            // == Inspection
            "coro.done",    // check if coroutine has finished
            "coro.promise", // get pointer to the yield-value slot in the frame
            "coro.current", // get handle to the currently running coroutine
            // == Cleanup
            "coro.destroy", // free frame (+ stack if stackful)
            // == Stackful stack management ─────────────────────────────────────
            "coro.stack.alloc", // allocate a native stack
            "coro.stack.free",  // release a native stack
            // == Yield value
            "coro.yield", // store a value into the promise slot then suspend
            "coro.await", // resume a coroutine and read its yielded value
        ]
    }

    fn matches(&self, name: &str) -> bool {
        self.valid_ops().contains(&name) || name.starts_with("coro.")
    }

    fn flags(&self, name: &str) -> OpFlags {
        match name {
            // suspend / end / transfer terminate the current execution context
            "coro.suspend" | "coro.end" | "coro.transfer" => OpFlags::IS_TERMINATOR,

            // pure reads / handle ops
            "coro.done" | "coro.promise" | "coro.current" => OpFlags::PURE,

            _ => OpFlags::empty(),
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn crate::parser::op::IrCstParser> {
        Some(self)
    }
}
