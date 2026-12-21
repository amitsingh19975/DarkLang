//! The heap of the programs the VM runs: `malloc`, `free`, `realloc`, `calloc`, `aligned_alloc` (and `posix_memalign`) as the VM's own C functions, over
//! mimalloc. The interpreter calls them as external functions, and the JIT gets the same functions as symbols (they are defined in ORC ahead of the
//! process's libc), so the memory of native code is accounted too.
//!
//! The heap only allocates; what is known of the blocks is the business of the [`Tracker`] it tells (`track(address, size)` after it allocates,
//! `untrack(address)` before it frees), which anything else can use the same way. With a tracker that keeps every block ([`Accounting::Full`]):
//!
//! * a block still live when the VM is dropped is a **leak**, reported with the stack of its allocation;
//! * `free` of an address that is not the start of a live block is **recorded and ignored** (it frees nothing): a double free (the address was freed
//!   before), a pointer into the middle of a block, or one that is not from this heap (a C library's `strdup`...);
//! * a block handed to Rust ([`Heap::adopt`], [`OwnedBlock`]) is no longer the VM's: it is not a leak, and Rust frees it.

use std::{
    cell::RefCell,
    ffi::c_void,
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
};

use libmimalloc_sys as mi;

pub use super::track::*;

/// The names of the functions of the heap, as programs call them.
pub const NAMES: [&str; 6] = [
    "malloc",
    "free",
    "realloc",
    "calloc",
    "aligned_alloc",
    "posix_memalign",
];

/// Whether `name` is a function of the heap.
pub fn is_heap_function(name: &str) -> bool {
    NAMES.contains(&name)
}

/// How much the heap keeps account of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accounting {
    /// Nothing: allocations go straight to mimalloc (no counters, no leak report, no bad-free detection). For programs whose ownership was verified.
    Off,
    /// Counters only (allocations, frees, live blocks and bytes): the report says how much was never freed, but not which blocks or where.
    Counters,
    /// Every block is known: the leak report with stacks, bad frees, host hand-over by address, memory checking. The default.
    Full,
}

/// mimalloc and a [`Tracker`]: the allocation, and what is kept of it according to the [`Accounting`].
pub struct Heap {
    tracker: Arc<Tracker>,
    /// An [`Accounting`], as a number (read on every allocation).
    accounting: AtomicU8,
    /// How many native calls of this heap's VM are running (see `enter_native`): which VM a thread that is not the VM's own belongs to, when there are
    /// several.
    entered: std::sync::atomic::AtomicUsize,
}

impl Default for Heap {
    fn default() -> Self {
        Heap {
            tracker: Tracker::new(),
            accounting: AtomicU8::new(Accounting::Full as u8),
            entered: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}
/// Runs native code in a way that it can be stopped from inside: the JIT's front end provides one (`setjmp` and `longjmp`, in its C++ shim).
pub trait NativeGuard: Send + Sync {
    /// Runs `f`, and says whether it ran to its end (`false`: [`NativeGuard::abort`] was called inside it).
    fn run(&self, f: &mut dyn FnMut()) -> bool;
    /// Whether the calling thread is inside a [`NativeGuard::run`].
    fn active(&self) -> bool;
    /// Goes back out of the innermost `run` of this thread, which then returns `false`. The frames between are not unwound (native code and the checks
    /// have nothing to drop).
    fn abort(&self) -> !;
}

static GUARD: parking_lot::RwLock<Option<Arc<dyn NativeGuard>>> = parking_lot::RwLock::new(None);

thread_local! {
    /// The report of the trap that stopped native code on this thread, until the call that was stopped takes it.
    static TRAPPED: RefCell<Option<Trapped>> = const { RefCell::new(None) };
}

/// A trap: what was wrong, and the check site it was found at.
pub struct Trapped {
    pub message: String,
    pub site: Option<CheckSite>,
    /// The report of a panic (`cf.panic`), with the source it marks.
    pub report: Option<super::panic::PanicReport>,
    /// Structured termination when stopped by an intercepted `exit` or `abort`.
    pub termination: Option<super::isolate::Termination>,
    /// The machine addresses of the stack the native code was stopped on, innermost first: the functions it was in, for a trace with more than the access.
    pub stack: Vec<usize>,
}

/// Where a check of the code the JIT builds stands: the function and the position (line and column, 0 based, in the IR text the JIT was given) of the access
/// it guards. The check passes its number to the runtime, which finds this again when the check refuses.
#[derive(Clone, Debug)]
pub struct CheckSite {
    pub function: String,
    pub line: usize,
    pub col: usize,
    /// The named parts of the source the access was written from, when the front end tagged it with a capture table (`~table`): a refusal marks them.
    pub table: Option<std::sync::Arc<CheckTable>>,
}

/// The places of a capture table, resolved when a check is registered (the code that fails carries only a number).
#[derive(Debug)]
pub struct CheckTable {
    /// The whole expression (`whole`), or where the op is written.
    pub primary: Option<crate::parser::ir::source::SourcePosition>,
    /// The other parts, by name.
    pub parts: Vec<(String, crate::parser::ir::source::SourcePosition)>,
}

impl CheckTable {
    /// The report of a refusal with `message`: the parts of the source marked, each with the text in `said` for its name, else a short one of its own.
    pub fn report(&self, message: &str, said: &[(&str, String)]) -> super::panic::PanicReport {
        let mut report = super::panic::PanicReport::new(message);
        report.primary = self.primary.clone();
        for (name, at) in &self.parts {
            let text = said
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, t)| t.clone())
                .unwrap_or_else(|| format!("this {name}"));
            report.labels.push(super::panic::PanicLabel {
                at: at.clone(),
                text,
            });
        }
        report
    }
}

static SITES: std::sync::OnceLock<dark_lang_adt::map::AppendVec<CheckSite>> =
    std::sync::OnceLock::new();

/// Makes a number for a check site (what the pass puts in the call).
pub fn register_site(function: &str, line: usize, col: usize, table: Option<CheckTable>) -> usize {
    SITES.get_or_init(Default::default).push(CheckSite {
        function: function.to_owned(),
        line,
        col,
        table: table.map(std::sync::Arc::new),
    })
}

/// The check site with this number.
pub fn check_site(id: i64) -> Option<CheckSite> {
    SITES.get()?.get(usize::try_from(id).ok()?).cloned()
}

/// Installs the way to stop native code from inside (once; the JIT does it when checks are asked for).
pub fn set_native_guard(guard: Arc<dyn NativeGuard>) {
    *GUARD.write() = Some(guard);
}

/// The guard, if one is installed.
pub fn native_guard() -> Option<Arc<dyn NativeGuard>> {
    GUARD.read().clone()
}

/// The report of the trap that stopped the native code this thread ran, if one did (and forgets it).
pub fn take_trap() -> Option<Trapped> {
    TRAPPED.with(|t| t.borrow_mut().take())
}

/// Stops native code at a refused access, with the report: the message with the frames of native code under it. Inside a [`NativeGuard::run`] the call that
/// started the native code comes back with the report as its error. Anywhere else (a thread native code made) the report goes to stderr and the process ends
/// (`_exit`: other threads may be in the middle of anything, so nothing runs that could wait for them).
pub fn trap(message: &str, site: i64) -> ! {
    trap_said(message, site, &[])
}

/// [`trap`], with the text some parts of the source are marked with (`index` is `"this index is 9"`).
pub fn trap_said(message: &str, site: i64, said: &[(&str, String)]) -> ! {
    let site = check_site(site);
    let report = site
        .as_ref()
        .and_then(|s| s.table.as_ref())
        .map(|t| t.report(message, said));
    if let Some(guard) = native_guard().filter(|g| g.active()) {
        TRAPPED.with(|t| {
            *t.borrow_mut() = Some(Trapped {
                message: message.to_owned(),
                site,
                report,
                termination: None,
                stack: super::track::native_stack_of(128),
            })
        });
        guard.abort();
    }
    // a thread native code made: no VM call to give the error to
    match &site {
        Some(s) => eprintln!(
            "{message}\n  at @{} (line {}, column {})",
            s.function,
            s.line + 1,
            s.col + 1
        ),
        None => eprintln!("{message}"),
    }
    // SAFETY: ends the process
    unsafe { libc::_exit(1) }
}

/// Whether `p` is in mimalloc's memory (a cheap test, a few ns): the heap's own block, as against a C library's or the stack's.
fn in_heap(p: *mut c_void) -> bool {
    // SAFETY: answers for any address
    unsafe { mi::mi_is_in_heap_region(p) }
}

/// Whether the system's allocator (libc's `malloc`) knows `p` as one of its live blocks. Where that can be asked safely of any pointer (macOS's
/// `malloc_size`), it is; elsewhere no pointer is claimed (an unknown pointer is then recorded and ignored).
#[cfg(target_os = "macos")]
fn libc_owns(p: *mut c_void) -> bool {
    unsafe extern "C" {
        fn malloc_size(ptr: *const c_void) -> usize;
    }
    // SAFETY: `malloc_size` returns 0 for a pointer that is not a block of the system's allocator, whatever it points at
    unsafe { malloc_size(p) > 0 }
}

#[cfg(not(target_os = "macos"))]
fn libc_owns(_: *mut c_void) -> bool {
    false
}

impl Heap {
    pub fn new() -> Arc<Heap> {
        Arc::new(Heap::default())
    }

    /// The record of the blocks: what the report, the checks and the counters are read from.
    pub fn tracker(&self) -> &Arc<Tracker> {
        &self.tracker
    }

    /// How much the heap keeps account of. Set it before the program allocates: a block made under one level is freed under the same one. Memory
    /// checking needs [`Accounting::Full`] and keeps it.
    ///
    /// Below `Full` a pointer that is not in the heap's memory is not freed by it (a C library's block goes back to libc where the system can say),
    /// and a block handed to the host has the size mimalloc gives it (its usable size), which may be a little more than was asked for.
    pub fn set_accounting(&self, level: Accounting) {
        if self.checking() && level != Accounting::Full {
            return;
        }
        self.accounting.store(level as u8, Ordering::Relaxed);
    }

    pub fn accounting(&self) -> Accounting {
        match self.accounting.load(Ordering::Relaxed) {
            0 => Accounting::Off,
            1 => Accounting::Counters,
            _ => Accounting::Full,
        }
    }

    /// Whether the site of each allocation is recorded (on by default).
    pub fn set_sites(&self, on: bool) {
        self.tracker.set_sites(on);
    }

    pub fn tracking_sites(&self) -> bool {
        self.tracker.tracking_sites() && self.accounting() == Accounting::Full
    }

    /// Turns the checking of memory accesses on or off (see [`Tracker::set_checking`]); it needs every block, so it brings `Full` accounting back.
    pub fn set_checking(&self, on: bool) {
        if on {
            self.set_accounting(Accounting::Full);
        }
        self.tracker.set_checking(on);
    }

    pub fn checking(&self) -> bool {
        self.tracker.checking()
    }

    pub fn check(&self, address: usize, len: usize, write: bool) -> Result<(), String> {
        self.tracker.check(address, len, write)
    }

    /// Strictly checks whether `[address, address + len)` lies completely within a live allocation of this heap.
    pub fn contains_live(&self, address: usize, len: usize) -> Result<bool, String> {
        self.tracker.contains_live(address, len)
    }

    pub fn check_native(&self, address: usize, len: usize, write: bool) -> Result<(), String> {
        self.tracker.check_native(address, len, write)
    }

    /// The code is stopped: the report, with the machine stack of the access, and the process ends. What native code does when a check refuses: the checks are
    /// calls that do not return when they fail, so the code needs no way to go on after a wrong access, and the report is at the access.
    pub fn trap(&self, message: &str, site: i64) -> ! {
        trap(message, site)
    }

    /// `__internal_dark_index(i, size, dim)`, called when the comparison in the code found the index out of bounds.
    pub fn trap_index(&self, index: i64, size: i64, dim: i64, site: i64) -> ! {
        trap_index(index, size, dim, site)
    }

    /// `__internal_dark_bounds(block, address, bytes, write)`: the code has shown that the access is outside `block`, a block it made.
    pub fn trap_bounds(
        &self,
        block: usize,
        address: usize,
        len: usize,
        write: bool,
        site: i64,
    ) -> ! {
        trap(
            &self.tracker.bounds_message(block, address, len, write),
            site,
        )
    }

    /// `__internal_dark_check(address, bytes, write)`: native code is about to access memory; it ends if the access is refused.
    pub fn check_or_trap(&self, address: usize, len: usize, write: bool, site: i64) {
        if let Err(message) = self.tracker.check_native(address, len, write) {
            trap(&message, site);
        }
    }

    pub fn escape_containing(&self, address: usize) {
        self.tracker.escape_containing(address);
    }

    pub fn mark_init(&self, address: usize, len: usize) {
        self.tracker.mark_init(address, len);
    }

    pub fn stats(&self) -> Stats {
        self.tracker.stats()
    }

    /// The `limit` biggest live blocks (see [`Tracker::largest`]).
    /// How many allocations there have been.
    pub fn allocation_count(&self) -> u64 {
        self.tracker.allocation_count()
    }

    /// A call that began after `since` allocations stopped: what it made and still has is left by the stop (see `Tracker::mark_stopped`).
    pub fn mark_stopped(&self, since: u64, reason: &str) {
        self.tracker.mark_stopped(since, reason);
    }

    /// Frees every live tracked allocation made after `since` (returning how many blocks were reclaimed).
    /// Used by test runners and isolated calls to reclaim heap memory after a panicked/aborted call.
    pub fn reclaim_since(&self, since: u64) -> usize {
        let addrs = self.tracker.take_since(since);
        let n = addrs.len();
        for addr in addrs {
            // SAFETY: every address in `Tracker::state.live` was allocated by this heap's mimalloc allocator
            // and has not been freed or handed over.
            unsafe { mi::mi_free(addr as *mut c_void) };
        }
        n
    }

    pub fn largest(&self, limit: usize) -> Vec<LiveBlock> {
        self.tracker.largest(limit)
    }

    /// What is wrong with the heap right now: the blocks still live, and the bad frees so far.
    pub fn report(&self) -> Report {
        self.tracker.report()
    }

    /// A block was made: what is kept of it depends on the accounting.
    fn made(&self, address: usize, size: usize, zeroed: bool) {
        match self.accounting() {
            Accounting::Off => {}
            // SAFETY: a block mimalloc just made
            Accounting::Counters => self
                .tracker
                .count_alloc(unsafe { mi::mi_usable_size(address as *const c_void) }),
            Accounting::Full if zeroed => self.tracker.track_zeroed(address, size),
            Accounting::Full => self.tracker.track(address, size),
        }
    }

    pub fn malloc(&self, size: usize) -> *mut c_void {
        // SAFETY: plain allocation
        let p = unsafe { mi::mi_malloc(size) };
        if !p.is_null() {
            self.made(p as usize, size, false);
        }
        p
    }

    pub fn calloc(&self, count: usize, size: usize) -> *mut c_void {
        let Some(total) = count.checked_mul(size) else {
            return std::ptr::null_mut();
        };
        // SAFETY: plain allocation
        let p = unsafe { mi::mi_zalloc(total) };
        if !p.is_null() {
            self.made(p as usize, total, true);
        }
        p
    }

    pub fn aligned_alloc(&self, align: usize, size: usize) -> *mut c_void {
        if align == 0 || !align.is_power_of_two() {
            return std::ptr::null_mut();
        }
        // SAFETY: plain allocation
        let p = unsafe { mi::mi_malloc_aligned(size, align) };
        if !p.is_null() {
            self.made(p as usize, size, false);
        }
        p
    }

    /// `posix_memalign`: 0 and the block in `*out`, or an error number.
    ///
    /// # Safety
    /// `out` must be valid for a write of a pointer.
    pub unsafe fn posix_memalign(&self, out: *mut *mut c_void, align: usize, size: usize) -> i32 {
        if align < std::mem::size_of::<usize>() || !align.is_power_of_two() {
            return libc::EINVAL;
        }
        let p = self.aligned_alloc(align, size);
        if p.is_null() {
            return libc::ENOMEM;
        }
        // SAFETY: the caller's contract
        unsafe { *out = p };
        0
    }

    /// `free`. With full accounting any pointer is checked (a bad free is recorded, not done).
    ///
    /// # Safety
    /// Below full accounting the pointer is trusted: `p` must be null, a live block of this heap, or a live block of the
    /// system's allocator. That is the program's word, as in C, given only where its ownership was verified.
    pub unsafe fn free(&self, p: *mut c_void) {
        if p.is_null() {
            return;
        }
        match self.accounting() {
            Accounting::Full => match self.tracker.untrack(p as usize) {
                // SAFETY: the block was made by this heap and is not freed yet (it was live in the tracker)
                Ok(_) => unsafe { mi::mi_free(p) },
                Err(BadKind::UnknownFree) if libc_owns(p) => {
                    // a C library's allocation (`strdup`, `getline`...) that the program frees with `free`: the system's allocator says it is its own,
                    // so it is its to free (it is not tracked: what a library allocates and forgets is not seen)
                    self.tracker.count_foreign();
                    // SAFETY: the system's allocator confirmed the block is its own and live
                    unsafe { libc::free(p) };
                }
                Err(kind) => self.tracker.record_bad(kind, p as usize),
            },
            level => {
                if !in_heap(p) {
                    // not ours: a C library's block goes back to it where the system can say so, and anything else is ignored
                    if libc_owns(p) {
                        self.tracker.count_foreign();
                        // SAFETY: the system's allocator confirmed the block is its own and live
                        unsafe { libc::free(p) };
                    }
                    return;
                }
                if level == Accounting::Counters {
                    // SAFETY: a block of this heap (the program's word)
                    self.tracker.count_free(unsafe { mi::mi_usable_size(p) });
                }
                // SAFETY: a block of this heap (the program's word)
                unsafe { mi::mi_free(p) };
            }
        }
    }

    /// `realloc`. With full accounting any pointer is checked (an unknown one is recorded, and gives null).
    ///
    /// # Safety
    /// As for [`Heap::free`]: below full accounting, `p` must be null or a live block of this heap or of the system's
    /// allocator.
    pub unsafe fn realloc(&self, p: *mut c_void, size: usize) -> *mut c_void {
        if p.is_null() {
            return self.malloc(size);
        }
        match self.accounting() {
            Accounting::Full => {
                let address = p as usize;
                if self.tracker.size_of(address).is_none() {
                    self.tracker.record_bad(BadKind::UnknownRealloc, address);
                    return std::ptr::null_mut();
                }
                // SAFETY: a live block of this heap
                let moved = unsafe { mi::mi_realloc(p, size) };
                if !moved.is_null() {
                    let _ = self.tracker.retrack(address, moved as usize, size);
                }
                moved
            }
            level => {
                if !in_heap(p) {
                    if libc_owns(p) {
                        // SAFETY: the system's allocator confirmed the block is its own and live
                        return unsafe { libc::realloc(p, size) };
                    }
                    return std::ptr::null_mut();
                }
                // SAFETY: a block of this heap (the program's word)
                let old = unsafe { mi::mi_usable_size(p) };
                // SAFETY: as above
                let moved = unsafe { mi::mi_realloc(p, size) };
                if !moved.is_null() && level == Accounting::Counters {
                    // SAFETY: the block just made
                    self.tracker
                        .count_resize(old, unsafe { mi::mi_usable_size(moved) });
                }
                moved
            }
        }
    }

    /// Takes the live block at `address` out of the VM's accounts: it is the host's now (not a leak), to be freed with [`OwnedBlock`].
    pub fn adopt(self: &Arc<Self>, address: usize) -> Result<OwnedBlock, String> {
        if self.accounting() == Accounting::Full {
            let len = self.tracker.forget(address)?;
            return Ok(OwnedBlock {
                ptr: address as *mut u8,
                len,
                heap: self.clone(),
            });
        }
        if !in_heap(address as *mut c_void) {
            return Err(format!("{address:#x} is not a block of the VM's heap"));
        }
        // SAFETY: the program's pointer, which the VM's heap made (a returned `own` result)
        let len = unsafe { mi::mi_usable_size(address as *const c_void) };
        match self.accounting() {
            // handed over, not freed: the free is not counted
            Accounting::Counters => self.tracker.count_handover(len),
            _ => {}
        }
        Ok(OwnedBlock {
            ptr: address as *mut u8,
            len,
            heap: self.clone(),
        })
    }
}

/// What a call handed over to the host (see `Vm::call_owned`).
pub enum Owned {
    /// Nothing: the result is not `own`, or is null.
    None,
    /// A block a pointer result pointed at.
    Block(OwnedBlock),
    /// The buffer of a memref result, with the descriptor that says how to read it.
    Memref(OwnedMemref),
}

impl Owned {
    pub fn is_none(&self) -> bool {
        matches!(self, Owned::None)
    }

    pub fn block(self) -> Option<OwnedBlock> {
        match self {
            Owned::Block(b) => Some(b),
            Owned::Memref(m) => Some(m.block),
            Owned::None => None,
        }
    }

    pub fn memref(self) -> Option<OwnedMemref> {
        match self {
            Owned::Memref(m) => Some(m),
            _ => None,
        }
    }
}

/// A memref the VM gave to the host: the buffer it allocated and what a memref knows about it. Freed when dropped.
pub struct OwnedMemref {
    /// The allocation (what `free` takes: the descriptor's `alloc` pointer).
    pub block: OwnedBlock,
    /// Where element `[0, 0, ...]` is in the block, in bytes (the descriptor's `aligned` pointer minus its `alloc` pointer).
    pub aligned_offset: usize,
    /// The descriptor's offset, sizes and strides, in elements.
    pub offset: i64,
    pub sizes: Vec<i64>,
    pub strides: Vec<i64>,
    pub elem_bytes: usize,
}

impl OwnedMemref {
    /// How many elements the memref has.
    pub fn len(&self) -> usize {
        self.sizes.iter().map(|s| (*s).max(0) as usize).product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The elements as bytes in row-major order (the memref's own order, whatever its strides), copied: the offset and the strides are applied.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.len() * self.elem_bytes);
        let rank = self.sizes.len();
        let mut index = vec![0i64; rank];
        let data = self.block.as_slice();
        for _ in 0..self.len() {
            let element = self.offset
                + index
                    .iter()
                    .zip(&self.strides)
                    .map(|(i, s)| i * s)
                    .sum::<i64>();
            let at = self.aligned_offset as i64 + element * self.elem_bytes as i64;
            match usize::try_from(at)
                .ok()
                .and_then(|at| data.get(at..at + self.elem_bytes))
            {
                Some(bytes) => out.extend_from_slice(bytes),
                None => out.extend(std::iter::repeat_n(0, self.elem_bytes)),
            }
            // the next index, last dimension fastest
            for d in (0..rank).rev() {
                index[d] += 1;
                if index[d] < self.sizes[d] {
                    break;
                }
                index[d] = 0;
            }
        }
        out
    }
}

/// A block that the VM gave to the host. It is freed when this is dropped (with the VM's allocator: mimalloc).
pub struct OwnedBlock {
    ptr: *mut u8,
    len: usize,
    heap: Arc<Heap>,
}

// SAFETY: it is a block of memory of its own; mimalloc frees from any thread
unsafe impl Send for OwnedBlock {}

impl OwnedBlock {
    pub fn address(&self) -> usize {
        self.ptr as usize
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: the block is `len` bytes and is ours until dropped
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, and `&mut self` is the only access
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Copies the bytes out and frees the block.
    pub fn into_vec(self) -> Vec<u8> {
        self.as_slice().to_vec()
    }

    /// Gives the block up without freeing it (the address stays valid for ever).
    pub fn leak(self) -> usize {
        let address = self.ptr as usize;
        std::mem::forget(self);
        address
    }

    /// The heap it came from.
    pub fn heap(&self) -> &Arc<Heap> {
        &self.heap
    }
}

impl Drop for OwnedBlock {
    fn drop(&mut self) {
        // SAFETY: the block came from `mi_malloc` and was taken out of the heap's map by `adopt`: nothing else frees it
        unsafe { mi::mi_free(self.ptr as *mut c_void) };
    }
}

// MARK: The checks of native code, as plain C functions

thread_local! {
    /// The heap of the VM whose native code this thread is running (set around each native call).
    static CURRENT: std::cell::Cell<*const Heap> = const { std::cell::Cell::new(std::ptr::null()) };
}

/// The heaps of the VMs that are alive. A thread that has none of its own (code the host started without a VM call, or a thread that native code makes, as
/// the threads of an OpenMP team) is checked against the only one there is; with several alive, against the only one whose native code is running; if
/// that is not one either nothing says which is meant, and it is not checked.
static FALLBACK: parking_lot::Mutex<Vec<std::sync::Weak<Heap>>> =
    parking_lot::Mutex::new(Vec::new());

/// Keeps a heap as this thread's for as long as it lives (the checks that native code calls find it there).
pub struct Current {
    previous: *const Heap,
    entered: *const Heap,
}

impl Drop for Current {
    fn drop(&mut self) {
        CURRENT.with(|c| c.set(self.previous));
        // SAFETY: the heap outlives the native call this guards
        unsafe { &*self.entered }
            .entered
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Makes `heap` the one this thread's native code is checked against, until the result is dropped.
pub fn enter_native(heap: &Heap) -> Current {
    heap.entered
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Current {
        previous: CURRENT.with(|c| c.replace(heap)),
        entered: heap,
    }
}

/// As [`enter_native`], for a heap known by its address.
///
/// # Safety
/// `heap` is alive for as long as the result is.
pub unsafe fn enter_native_raw(heap: *const Heap) -> Current {
    // SAFETY: by the contract
    enter_native(unsafe { &*heap })
}

/// The heap of the VM that this thread's native code belongs to (this thread's own, else the one `with_heap` finds for a thread of the host's), as an
/// address; null when there is none. A parallel loop gives it to the threads of its team.
pub fn team_heap() -> *const Heap {
    let current = CURRENT.with(std::cell::Cell::get);
    if !current.is_null() {
        return current;
    }
    let mut all = FALLBACK.lock();
    all.retain(|w| w.strong_count() > 0);
    if all.len() == 1 {
        return all[0].upgrade().map_or(std::ptr::null(), |h| Arc::as_ptr(&h));
    }
    std::ptr::null()
}

/// Lists a VM's heap for the host threads that have no VM call of their own (see `FALLBACK`).
pub fn set_fallback(heap: &Arc<Heap>) {
    let mut all = FALLBACK.lock();
    all.retain(|w| w.strong_count() > 0);
    all.push(Arc::downgrade(heap));
}

/// Runs `f` with the heap native code on this thread is checked against, if there is one.
pub(super) fn with_current_heap<R>(f: impl FnOnce(&Heap) -> R) -> Option<R> {
    let current = CURRENT.with(std::cell::Cell::get);
    if current.is_null() {
        return None;
    }
    // SAFETY: set by `enter_native` around a call the heap's VM is making, so it is alive
    Some(f(unsafe { &*current }))
}

fn with_heap<R: Default>(f: impl FnOnce(&Heap) -> R) -> R {
    let current = CURRENT.with(std::cell::Cell::get);
    if !current.is_null() {
        // SAFETY: set by `enter_native` around a call the heap's VM is making, so it is alive
        f(unsafe { &*current })
    } else {
        let only = {
            let mut all = FALLBACK.lock();
            all.retain(|w| w.strong_count() > 0);
            if all.len() == 1 {
                all[0].upgrade()
            } else {
                // the VMs that are in native code now: when it is one, the thread is its (a team of threads its loop made)
                let running: Vec<Arc<Heap>> = all
                    .iter()
                    .filter_map(|w| w.upgrade())
                    .filter(|h| h.entered.load(std::sync::atomic::Ordering::Relaxed) > 0)
                    .collect();
                if running.len() == 1 {
                    running.into_iter().next()
                } else {
                    None
                }
            }
        };
        match only {
            Some(heap) => f(&heap),
            None => R::default(),
        }
    }
}

/// `__internal_dark_check(address, bytes, write, site)`: as a C function of its own (a call through libffi's closure costs more than the check).
pub unsafe extern "C" fn native_check(address: usize, bytes: usize, write: usize, site: usize) {
    with_heap(|h| h.check_or_trap(address, bytes, write != 0, site as i64));
}

/// `__internal_dark_index(index, size, dim, site)`.
pub unsafe extern "C" fn native_index(index: usize, size: usize, dim: usize, site: usize) {
    trap_index(index as i64, size as i64, dim as i64, site as i64)
}

/// `__internal_dark_escape(address)`.
pub unsafe extern "C" fn native_escape(address: usize) {
    with_heap(|h| h.escape_containing(address));
}

/// `__internal_dark_bounds(block, address, bytes, write, site)`.
pub unsafe extern "C" fn native_bounds(
    block: usize,
    address: usize,
    bytes: usize,
    write: usize,
    site: usize,
) {
    with_heap::<()>(|h| {
        h.trap_bounds(block, address, bytes, write != 0, site as i64);
    });
    trap("an access outside a block", site as i64)
}

/// `malloc` and the rest of the heap's functions, for native code, as C functions of their own.
pub unsafe extern "C" fn native_malloc(size: usize) -> usize {
    with_heap(|h| h.malloc(size) as usize)
}

pub unsafe extern "C" fn native_calloc(count: usize, size: usize) -> usize {
    with_heap(|h| h.calloc(count, size) as usize)
}

pub unsafe extern "C" fn native_aligned_alloc(align: usize, size: usize) -> usize {
    with_heap(|h| h.aligned_alloc(align, size) as usize)
}

pub unsafe extern "C" fn native_realloc(old: usize, size: usize) -> usize {
    // SAFETY: the program's word, as `realloc` says
    with_heap(|h| unsafe { h.realloc(old as *mut c_void, size) } as usize)
}

pub unsafe extern "C" fn native_free(address: usize) {
    // SAFETY: the program's word, as `free` says
    with_heap(|h| unsafe { h.free(address as *mut c_void) });
}

pub unsafe extern "C" fn native_posix_memalign(out: usize, align: usize, size: usize) -> i32 {
    // SAFETY: the program's pointer for the result, as `posix_memalign` says
    with_heap(|h| unsafe { h.posix_memalign(out as *mut *mut c_void, align, size) } as i32)
}

pub unsafe extern "C" fn native_memcpy(to: usize, from: usize, len: usize) -> usize {
    with_heap(|h| {
        // native code copied into a block: the bytes are written
        if h.checking() {
            h.mark_init(to, len);
        }
    });
    // SAFETY: the program's pointers and length, as `memcpy` says
    unsafe { libc::memcpy(to as *mut c_void, from as *const c_void, len) as usize }
}

/// Stops native code at a `cf.panic`: as [`trap`], with the report of the panic (the message, the source it marks) and the place the frame of its trace is.
pub fn trap_report(report: super::panic::PanicReport, site: Option<CheckSite>) -> ! {
    if let Some(guard) = native_guard().filter(|g| g.active()) {
        TRAPPED.with(|t| {
            *t.borrow_mut() = Some(Trapped {
                message: report.message.clone(),
                site,
                report: Some(report),
                termination: None,
                stack: super::track::native_stack_of(128),
            })
        });
        guard.abort();
    }
    // a thread native code made: no VM call to give the error to
    eprintln!("{}", report.render());
    // SAFETY: ends the process
    unsafe { libc::_exit(1) }
}

/// Records `trapped` and longjmps out of an active [`NativeGuard::run`], or exits the process with `fallback_code`
/// if called on a detached thread with no guard installed.
pub(crate) fn trap_trapped(trapped: Trapped, fallback_code: i32) -> ! {
    if let Some(guard) = native_guard().filter(|g| g.active()) {
        TRAPPED.with(|t| *t.borrow_mut() = Some(trapped));
        guard.abort();
    }
    // Detached thread with no guard: fall back to ending the process.
    // SAFETY: ends the process
    unsafe { libc::_exit(fallback_code) }
}

impl Heap {
    /// A string a message names by a pointer and a length, read for the message of a panic: with memory checking on the range must be a live block's, and
    /// whatever it is, it is cut at 1 KiB. A panic must not fail on its own message, so a range that cannot be read is written as what it is.
    pub fn read_message_string(&self, address: usize, length: usize) -> String {
        const MAX: usize = 1024;
        if address == 0 {
            return "<null>".into();
        }
        let len = length.min(MAX);
        if self.checking() && self.check(address, len, false).is_err() {
            return "<invalid string>".into();
        }
        // SAFETY: the program's pointer and length, read as bytes; with checking on it was a live block of the heap
        let bytes = unsafe { std::slice::from_raw_parts(address as *const u8, len) };
        let mut text = String::from_utf8_lossy(bytes).into_owned();
        if length > MAX {
            text.push('…');
        }
        text
    }
}

/// An index of a `memref` found out of bounds: the message, and the parts of the source marked (the index with its value, the array with its size).
pub fn trap_index(index: i64, size: i64, dim: i64, site: i64) -> ! {
    trap_said(
        &format!("index {index} is out of bounds for dimension {dim} of size {size}"),
        site,
        &[
            ("index", format!("this index is {index}")),
            ("array", format!("has {size} elements")),
        ],
    )
}
