use crate::{context::VMContext, ids::FunctionId, utils::CallFrame, value::Value};

pub(crate) struct Coro {
    pub(crate) state: CoroState,
    pub(crate) fn_id: FunctionId,
    /// False until the first CoroResume; distinguishes "start" from "resume".
    pub(crate) fn_started: bool,
    /// Saved virtual call stack.
    pub(crate) frames: Vec<CallFrame>,
    /// Coroutine's own isolated stack allocator.
    /// AllocStack calls inside the coroutine go here, never into the
    /// caller's VMContext.
    pub(crate) context: VMContext,
    pub(crate) inbox: Option<Value>,
    pub(crate) outbox: Option<Value>,
}

/// Coroutine lifecycle state. Returned by CoroGetState as a vec<1, u8>.
/// Matches the byte values used at runtime in the coroutine header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum CoroState {
    /// Coroutine has been created but not yet resumed, or has yielded and is
    /// waiting to be resumed again. CoroResume may be called.
    Suspended = 0,
    /// Coroutine is currently executing. CoroResume must not be called.
    /// CoroYield may be called from inside the coroutine.
    Running = 1,
    /// Coroutine function returned normally. The return value was delivered to
    /// the last CoroResume caller. CoroDestroy must be called.
    Done = 2,
}
