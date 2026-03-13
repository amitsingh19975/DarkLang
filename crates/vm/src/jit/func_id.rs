use dark_lang_common::index::Index;

use crate::ids::FunctionId;

/// These are **not** real bytecode functions — they are sentinel IDs that the
/// HIR translator, optimiser, and code-gen backend use to represent calls that
/// must lower to specific runtime implementations rather than to user code.
///
/// # Naming convention
///
/// IDs in the range `0xFFFF_0000 ..= 0xFFFF_FFFE` are reserved for the runtime.
/// User function IDs are allocated from 0 upward and will never reach this range
/// in practice (the module format uses a u32 count field, so the max user
/// function count is 2^32 − 1, but the linker rejects any module that would
/// alias reserved IDs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FuncId(i32);

impl FuncId {
    const fn from_u32(val: u32) -> Self {
        Self(val as i32)
    }

    pub const INVALID: FuncId = FuncId::from_u32(0xFFFF_FFFF);

    // =========================================================================
    // MARK: Memory
    // =========================================================================

    /// `rt_realloc(ptr, new_size, align) -> *mut u8`
    ///
    /// Wraps the platform `realloc`; handles null-ptr (behaves as `malloc`),
    /// zero-size (behaves as `free`, returns null), and alignment upgrade.
    /// Returns null on failure; the original allocation is left intact.
    ///
    /// Lowered from `HeapRealloc`.
    pub const RT_REALLOC: FuncId = FuncId::from_u32(0xFFFF_0001);

    /// `rt_alloc_zeroed(count, elem_size, align) -> *mut u8`
    ///
    /// Allocates `count * elem_size` bytes (traps `SizeOverflow` on multiply
    /// overflow), zeroes the result, and returns null on failure.
    ///
    /// Lowered from `HeapAllocZeroed`.
    pub const RT_ALLOC_ZEROED: FuncId = FuncId::from_u32(0xFFFF_0002);

    // =========================================================================
    // MARK: Callbacks
    // =========================================================================

    /// `rt_make_callback(fn_id: u32, cc: u8) -> *const ()`
    ///
    /// Allocates an executable trampoline stub in native memory that, when
    /// called from C with the specified calling convention, re-enters the VM
    /// to execute the function identified by `fn_id`.
    ///
    /// Lowered from `MakeCallback`.
    pub const RT_MAKE_CALLBACK: FuncId = FuncId::from_u32(0xFFFF_0003);

    // =========================================================================
    // MARK: Intrinsics
    // =========================================================================

    /// `rt_call_depth() -> u64`
    ///
    /// Returns the current VM call stack depth.  Depth 0 = top-level entry.
    /// Used to guard against unbounded recursion in CTFE.
    ///
    /// Lowered from `CallDepth`.
    pub const RT_CALL_DEPTH: FuncId = FuncId::from_u32(0xFFFF_0010);

    /// `rt_spin_hint()`
    ///
    /// Emits a spin-loop body hint instruction (`PAUSE` on x86, `YIELD` on
    /// ARM).  Lowers to inline asm; the `Call` node is pattern-matched in
    /// code-gen and never generates an actual function call.
    ///
    /// Lowered from `SpinHint`.
    pub const RT_SPIN_HINT: FuncId = FuncId::from_u32(0xFFFF_0011);

    /// `rt_breakpoint()`
    ///
    /// Emits a software breakpoint (`INT3` on x86, `BRK #0` on ARM).  Like
    /// `RT_SPIN_HINT`, this is pattern-matched in code-gen to inline asm.
    ///
    /// Lowered from `Breakpoint`.
    pub const RT_BREAKPOINT: FuncId = FuncId::from_u32(0xFFFF_0012);

    // =========================================================================
    // MARK: Threads
    // =========================================================================

    /// `rt_thread_spawn(fn_id: u32, args: *const (), n_args: usize) -> *mut ThreadHandle`
    ///
    /// Creates a new OS thread executing the given VM function and returns an
    /// opaque heap-allocated handle.  In CTFE mode runs synchronously.
    ///
    /// Lowered from `ThreadSpawn`.
    pub const RT_THREAD_SPAWN: FuncId = FuncId::from_u32(0xFFFF_0020);

    /// `rt_thread_join(handle: *mut ThreadHandle) -> *const ()`
    ///
    /// Blocks until the thread exits, returns its value, and frees the handle.
    ///
    /// Lowered from `ThreadJoin`.
    pub const RT_THREAD_JOIN: FuncId = FuncId::from_u32(0xFFFF_0021);

    /// `rt_thread_detach(handle: *mut ThreadHandle)`
    ///
    /// Releases the handle without waiting; the thread runs to completion
    /// independently.
    ///
    /// Lowered from `ThreadDetach`.
    pub const RT_THREAD_DETACH: FuncId = FuncId::from_u32(0xFFFF_0022);

    /// `rt_thread_id() -> u64`
    ///
    /// Returns an opaque identifier for the calling thread, unique among all
    /// currently live threads in the process.  Equivalent to `pthread_self()`
    /// cast to `u64`.
    ///
    /// Lowered from `ThreadId`.
    pub const RT_THREAD_ID: FuncId = FuncId::from_u32(0xFFFF_0023);

    /// `rt_thread_yield()`
    ///
    /// Voluntarily yields the calling thread's time slice.  Equivalent to
    /// `sched_yield()` / `SwitchToThread()`.
    ///
    /// Lowered from `ThreadYield`.
    pub const RT_THREAD_YIELD: FuncId = FuncId::from_u32(0xFFFF_0024);

    // =========================================================================
    // MARK: Thread-local storage
    // =========================================================================

    /// `rt_tls_create(destructor_fn_id: i32) -> u64`
    ///
    /// Allocates a process-wide TLS slot.  `destructor_fn_id` is a VM
    /// function ID called on thread exit when the slot value is non-null
    /// (`-1` = no destructor).  Returns an opaque `u64` key.
    ///
    /// Lowered from `TlsCreate`.
    pub const RT_TLS_CREATE: FuncId = FuncId::from_u32(0xFFFF_0030);

    /// `rt_tls_destroy(key: u64)`
    ///
    /// Releases a TLS key.  Does not call the destructor for any thread.
    ///
    /// Lowered from `TlsDestroy`.
    pub const RT_TLS_DESTROY: FuncId = FuncId::from_u32(0xFFFF_0031);

    /// `rt_tls_get(key: u64) -> *mut ()`
    ///
    /// Returns the calling thread's value for the given key (null if unset).
    ///
    /// Lowered from `TlsGet`.
    pub const RT_TLS_GET: FuncId = FuncId::from_u32(0xFFFF_0032);

    /// `rt_tls_set(key: u64, val: *mut ())`
    ///
    /// Writes a value into the calling thread's TLS slot for the given key.
    ///
    /// Lowered from `TlsSet`.
    pub const RT_TLS_SET: FuncId = FuncId::from_u32(0xFFFF_0033);

    // =========================================================================
    // MARK: Coroutines
    // =========================================================================

    /// `rt_coro_create(fn_id: u32, stack_size: usize) -> *mut CoroHandle`
    ///
    /// Allocates a coroutine stack and header.  The coroutine begins in the
    /// `Suspended` state; the first `rt_coro_resume` call transfers initial
    /// arguments.
    ///
    /// Lowered from `CoroCreate`.
    pub const RT_CORO_CREATE: FuncId = FuncId::from_u32(0xFFFF_0040);

    /// `rt_coro_resume(handle: *mut CoroHandle, in_val: *const ()) -> *const ()`
    ///
    /// Transfers control to a suspended coroutine, passing `in_val` as the
    /// result of its last `CoroYield`.  Blocks until the coroutine yields or
    /// returns.  Returns the yielded / returned value.
    ///
    /// Lowered from `CoroResume`.
    pub const RT_CORO_RESUME: FuncId = FuncId::from_u32(0xFFFF_0041);

    /// `rt_coro_yield(val: *const ())`
    ///
    /// Suspends the current coroutine, delivering `val` to the waiting
    /// `rt_coro_resume` caller.  Execution continues here on the next resume.
    ///
    /// Lowered from `CoroYield`.
    pub const RT_CORO_YIELD: FuncId = FuncId::from_u32(0xFFFF_0042);

    /// `rt_coro_get_state(handle: *mut CoroHandle) -> u8`
    ///
    /// Returns the lifecycle state of the coroutine:
    /// `0` = Suspended, `1` = Running, `2` = Done.
    ///
    /// Lowered from `CoroGetState`.
    pub const RT_CORO_GET_STATE: FuncId = FuncId::from_u32(0xFFFF_0043);

    /// `rt_coro_destroy(handle: *mut CoroHandle)`
    ///
    /// Frees the coroutine stack and header.  The coroutine must be
    /// `Suspended` or `Done`; traps if `Running`.
    ///
    /// Lowered from `CoroDestroy`.
    pub const RT_CORO_DESTROY: FuncId = FuncId::from_u32(0xFFFF_0044);

    // =========================================================================
    // MARK: Matrix / GEMM
    // =========================================================================

    /// `rt_mat_mul_acc(dst: *mut Tile, a: *const Tile, b: *const Tile, op: u8, signed: u8)`
    ///
    /// Software GEMM fallback: `dst op= a * b`.
    ///
    /// This call is **temporary** — the `sme_fuse` HIR pass replaces it with
    /// a K-deep loop of `ZaOuterProduct` nodes before the optimiser runs.
    /// On a machine without SME the loop lowers to NEON or scalar code.
    /// On SME hardware the outer-product nodes lower directly to
    /// `FMOPA` / `SMOPA` / `BFMOPA` etc.
    ///
    /// The `rt_mat_mul_acc` C function therefore exists only as a CTFE
    /// interpreter fallback, never as a JIT code-gen target.
    ///
    /// Lowered from `MatMulAcc`.
    pub const RT_MAT_MUL_ACC: FuncId = FuncId::from_u32(0xFFFF_0050);
}

impl FuncId {
    pub fn new(val: i32) -> Self {
        Self::from_raw(val)
    }

    #[inline]
    pub fn is_runtime(self) -> bool {
        self.as_unsigned() >= 0xFFFF_0000
    }
}

impl Index for FuncId {
    fn value(&self) -> dark_lang_common::index::IndexType {
        self.0
    }

    fn from_raw(value: dark_lang_common::index::IndexType) -> Self {
        Self(value)
    }

    fn is_valid(&self) -> bool {
        *self != Self::INVALID
    }
}

impl Default for FuncId {
    fn default() -> Self {
        Self::INVALID
    }
}

impl std::fmt::Display for FuncId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_valid() {
            write!(f, "FuncId::from_u32({})", self.as_unsigned())
        } else {
            write!(f, "FuncId::from_u32(<invalid>)")
        }
    }
}

impl From<FunctionId> for FuncId {
    fn from(value: FunctionId) -> Self {
        assert!(value.is_valid());
        Self::new(value.value())
    }
}
