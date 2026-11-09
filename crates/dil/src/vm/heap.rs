//! The heap of the programs the VM runs: `malloc`, `free`, `realloc`, `calloc`, `aligned_alloc` (and `posix_memalign`) as the VM's own C functions, over
//! mimalloc, that know every block a program has allocated. The interpreter calls them as external functions, and the JIT gets the same functions as
//! symbols (they are defined in ORC ahead of the process's libc), so the memory of native code is tracked too.
//!
//! What it knows: each live block (address, size, where it was allocated: the VM's call stack, or for native code the machine addresses of the
//! stack), in a map ordered by address, so that a pointer can be asked "is this inside a block I made?". What it does with that:
//!
//! * a block still live when the VM is dropped is a **leak**, reported with the stack of its allocation;
//! * `free` of an address that is not the start of a live block is **recorded and ignored** (it frees nothing): a double free (the address was freed
//!   before), a pointer into the middle of a block, or one that is not from this heap (a C library's `strdup`...);
//! * a block handed to Rust ([`Heap::adopt`], [`OwnedBlock`]) is no longer the VM's: it is not a leak, and Rust frees it.

use std::{
    cell::RefCell,
    collections::{BTreeMap, VecDeque},
    ffi::c_void,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use dark_lang_diagnostics::{
    config::RendererConfig,
    stacktrace::{Frame, StackTrace, StackTraceOptions, Thread, ThreadInfo, thread_to_string},
};
use libmimalloc_sys as mi;
use parking_lot::Mutex;

use super::backtrace::Backtrace;
use crate::parser::ir::ids::OpId;

/// The names of the functions of the heap, as programs call them.
pub const NAMES: [&str; 6] = ["malloc", "free", "realloc", "calloc", "aligned_alloc", "posix_memalign"];

/// What `memref.alloc`, `dealloc`, `realloc` and `copy` lower to (see `dialects/memref/lower.rs`): a program that uses them need not declare these.
pub const RUNTIME_DECLARATIONS: [(&str, &str); 4] = [
    ("malloc", "func.func private @malloc(index) -> ptr"),
    ("free", "func.func private @free(ptr)"),
    ("realloc", "func.func private @realloc(ptr, index) -> ptr"),
    ("memcpy", "func.func private @memcpy(ptr, ptr, index)"),
];

/// Whether `name` is a function of the heap.
pub fn is_heap_function(name: &str) -> bool {
    NAMES.contains(&name)
}

/// Where a block was allocated.
#[derive(Clone)]
pub enum Site {
    /// By the VM's code: its call stack.
    Vm(Backtrace),
    /// By native code (the JIT, a C library calling in): the machine addresses of its stack.
    Native(Vec<usize>),
    Unknown,
}

struct Block {
    size: usize,
    site: Site,
    thread: Option<Arc<str>>,
    /// With memory checking on: one bit for each byte, set once the byte has been written (`None`: not tracked, every byte counts as written).
    init: Option<Vec<u64>>,
}

/// A block that was freed lately: what a use after free is told.
struct Freed {
    size: usize,
    alloc: Site,
    freed_at: Site,
}

/// What was wrong with a `free` or a `realloc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BadKind {
    /// The address was freed before.
    DoubleFree,
    /// A pointer into a block, not its start.
    InteriorFree,
    /// Not an address of this heap at all (a C library's allocation, or nonsense).
    UnknownFree,
    /// `realloc` of an address that is not a live block.
    UnknownRealloc,
}

pub struct BadFree {
    pub kind: BadKind,
    pub address: usize,
    pub site: Site,
    pub thread: Option<String>,
}

#[derive(Default)]
struct State {
    live: BTreeMap<usize, Block>,
    /// The blocks freed lately (by start address), to tell a double free from a foreign pointer, and a use after free from a stray address.
    freed: BTreeMap<usize, Freed>,
    freed_order: VecDeque<usize>,
    bad: Vec<BadFree>,
}

const REMEMBERED: usize = 1 << 16;

impl State {
    fn remember_freed(&mut self, address: usize, block: Block, freed_at: Site) {
        if self.freed.insert(address, Freed { size: block.size, alloc: block.site, freed_at }).is_none() {
            self.freed_order.push_back(address);
            while self.freed_order.len() > REMEMBERED {
                if let Some(old) = self.freed_order.pop_front() {
                    self.freed.remove(&old);
                }
            }
        }
    }

    /// The live block that contains `address`, if any: its start.
    fn containing(&self, address: usize) -> Option<usize> {
        let (&start, block) = self.live.range(..=address).next_back()?;
        (address < start + block.size.max(1)).then_some(start)
    }
}

/// The counters that are always kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub allocations: u64,
    pub frees: u64,
    pub live_blocks: usize,
    pub live_bytes: usize,
    pub peak_bytes: usize,
    /// Frees of memory a C library allocated (`strdup`, ...) that the system's allocator confirmed was its own: passed on to it.
    pub foreign_frees: u64,
}

pub struct Heap {
    state: Mutex<State>,
    /// Record where each block is allocated (the VM stack or the native one); off, only the counters and the live blocks are kept.
    sites: AtomicBool,
    /// Check every access of the program against the blocks (see [`Heap::check`]).
    checking: AtomicBool,
    allocations: AtomicU64,
    frees: AtomicU64,
    foreign_frees: AtomicU64,
    live_bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
}

impl Default for Heap {
    fn default() -> Self {
        Heap {
            state: Mutex::new(State::default()),
            sites: AtomicBool::new(true),
            checking: AtomicBool::new(false),
            allocations: AtomicU64::new(0),
            frees: AtomicU64::new(0),
            foreign_frees: AtomicU64::new(0),
            live_bytes: AtomicUsize::new(0),
            peak_bytes: AtomicUsize::new(0),
        }
    }
}

thread_local! {
    /// The stack of the VM code that is calling the heap right now (the interpreter sets it just before a call of a heap function).
    static SITE: RefCell<Option<Backtrace>> = const { RefCell::new(None) };
}

/// The interpreter says where the next call of a heap function on this thread comes from.
pub(super) fn set_site(backtrace: Backtrace) {
    SITE.with(|s| *s.borrow_mut() = Some(backtrace));
}

pub(super) fn clear_site() {
    SITE.with(|s| *s.borrow_mut() = None);
}

/// The bounds of this thread's stack, `(lowest address, one past the highest)`; `None` when the platform cannot say.
fn stack_bounds() -> Option<(usize, usize)> {
    thread_local! {
        static BOUNDS: Option<(usize, usize)> = {
            // SAFETY: plain pthread queries about the calling thread
            #[cfg(target_os = "macos")]
            unsafe {
                let me = libc::pthread_self();
                let top = libc::pthread_get_stackaddr_np(me) as usize;
                let size = libc::pthread_get_stacksize_np(me);
                (top != 0 && size != 0).then(|| (top - size, top))
            }
            #[cfg(target_os = "linux")]
            unsafe {
                let mut attributes: libc::pthread_attr_t = std::mem::zeroed();
                if libc::pthread_getattr_np(libc::pthread_self(), &mut attributes) != 0 {
                    None
                } else {
                    let (mut base, mut size) = (std::ptr::null_mut::<c_void>(), 0usize);
                    let ok = libc::pthread_attr_getstack(&attributes, &mut base, &mut size) == 0;
                    libc::pthread_attr_destroy(&mut attributes);
                    (ok && !base.is_null()).then(|| (base as usize, base as usize + size))
                }
            }
            #[cfg(not(any(target_os = "macos", target_os = "linux")))]
            { None }
        };
    }
    BOUNDS.with(|b| *b)
}

/// The machine addresses of the calling stack: the return addresses along the chain of frame pointers (JIT code has no unwind tables registered, so
/// the system's unwinder skips it; the frame pointer chain, which the platforms' ABIs keep, does not). The chain is followed only inside this
/// thread's own stack, so reading it needs no care.
#[inline(never)]
fn native_stack() -> Vec<usize> {
    let mut frame: usize;
    // SAFETY: only reads the frame pointer register
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("mov {}, x29", out(reg) frame);
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!("mov {}, rbp", out(reg) frame);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        frame = 0;
    }
    let Some((low, high)) = stack_bounds() else { return Vec::new() };
    let mut out = Vec::new();
    for _ in 0..48 {
        // a frame is two words inside the stack, aligned
        if frame % 8 != 0 || frame < low || frame + 16 > high {
            break;
        }
        // SAFETY: the two words are inside this thread's stack (checked above)
        let (next, ret) = unsafe { (*(frame as *const usize), *((frame + 8) as *const usize)) };
        if ret == 0 {
            break;
        }
        out.push(ret);
        // the chain goes up the stack
        if next <= frame {
            break;
        }
        frame = next;
    }
    out
}

/// Whether any heap is checking accesses (the check in `memory::load` and `store` costs nothing while none is).
static ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The heap whose checks the program running on this thread is under.
    static CHECKED: RefCell<Option<Arc<Heap>>> = const { RefCell::new(None) };
}

/// While alive, the accesses of the program on this thread are checked against `heap`.
pub(super) struct CheckGuard(Option<Arc<Heap>>);

pub(super) fn enter_check(heap: &Arc<Heap>) -> CheckGuard {
    CheckGuard(CHECKED.with(|c| c.borrow_mut().replace(heap.clone())))
}

impl Drop for CheckGuard {
    fn drop(&mut self) {
        CHECKED.with(|c| *c.borrow_mut() = self.0.take());
    }
}

/// Whether accesses must be checked at all (cheap).
pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// The check `memory::load` and `store` make before they touch memory.
pub(crate) fn check_access(address: usize, len: usize, write: bool) -> Result<(), String> {
    if !active() {
        return Ok(());
    }
    CHECKED.with(|c| match c.borrow().as_ref() {
        Some(heap) => heap.check(address, len, write),
        None => Ok(()),
    })
}

fn set_bits(bits: &mut [u64], start: usize, len: usize) {
    for byte in start..start + len {
        if let Some(word) = bits.get_mut(byte / 64) {
            *word |= 1u64 << (byte % 64);
        }
    }
}

/// The offset of the first byte of `start..start + len` whose bit is not set.
fn first_unset(bits: &[u64], start: usize, len: usize) -> Option<usize> {
    (start..start + len).find(|byte| bits.get(byte / 64).is_none_or(|w| w & (1u64 << (byte % 64)) == 0))
}

/// A site in a few words: the innermost functions with their lines.
fn describe_site(site: &Site) -> String {
    match site {
        Site::Vm(trace) => {
            let frames: Vec<String> = trace
                .frames
                .iter()
                .filter(|f| !f.native)
                .take(3)
                .map(|f| match f.position() {
                    Some((line, ..)) => format!("@{} line {}", f.function, line + 1),
                    None => format!("@{}", f.function),
                })
                .collect();
            frames.join(" ← ")
        }
        Site::Native(addresses) => addresses.iter().map(|a| symbolize(*a)).find(|n| n.starts_with('@')).unwrap_or_else(|| "native code".to_owned()),
        Site::Unknown => "an unknown place".to_owned(),
    }
}

static NATIVE_SYMBOLS: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

/// Tells the heap where a native function starts, so that a native stack can be shown with names (the JIT does it for what it compiles).
pub fn register_native(name: &str, address: usize) {
    NATIVE_SYMBOLS.lock().push((address, name.to_owned()));
}

/// The names [`Report::render`] shows for machine addresses (what a native site is made of).
pub fn symbolize_all(addresses: &[usize]) -> Vec<String> {
    addresses.iter().map(|a| symbolize(*a)).collect()
}

/// A name for a machine address: a function the JIT made, else the nearest symbol the loader knows.
fn symbolize(address: usize) -> String {
    {
        let symbols = NATIVE_SYMBOLS.lock();
        // the function that starts last before the address (a function is not 1 MiB long)
        if let Some((start, name)) = symbols.iter().filter(|(s, _)| *s <= address && address - *s < (1 << 20)).max_by_key(|(s, _)| *s) {
            return format!("@{name} (native, +{:#x})", address - start);
        }
    }
    // SAFETY: `dladdr` only reads the loader's tables
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(address as *const c_void, &mut info) != 0 && !info.dli_sname.is_null() {
            let name = std::ffi::CStr::from_ptr(info.dli_sname).to_string_lossy();
            return format!("{name} (native, +{:#x})", address.wrapping_sub(info.dli_saddr as usize));
        }
    }
    format!("{address:#x} (native)")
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

    /// Whether the site of each allocation is recorded (on by default).
    pub fn set_sites(&self, on: bool) {
        self.sites.store(on, Ordering::Relaxed);
    }

    /// Turns the checking of memory accesses on or off. Turn it on before the program allocates: only blocks made while it is on know which of their
    /// bytes were written.
    pub fn set_checking(&self, on: bool) {
        if on {
            ACTIVE.store(true, Ordering::Relaxed);
        }
        self.checking.store(on, Ordering::Relaxed);
    }

    pub fn checking(&self) -> bool {
        self.checking.load(Ordering::Relaxed)
    }

    /// The program is about to read or write `len` bytes at `address`: an error message when that is a use after free, goes beyond a block (or
    /// comes just before or after one), or reads bytes of a block that were never written. An address that is none of the heap's (the stack, static
    /// data, a C library's memory) is not judged. A write marks its bytes as written.
    pub fn check(&self, address: usize, len: usize, write: bool) -> Result<(), String> {
        const NEAR: usize = 16;
        let len = len.max(1);
        let verb = if write { "write" } else { "read" };
        let mut state = self.state.lock();
        let describe = |site: &Site| describe_site(site);
        // inside a live block (or past its end)
        if let Some((&start, block)) = state.live.range(..=address).next_back() {
            let end = start + block.size;
            if address < end.max(start + 1) {
                if address + len > end {
                    return Err(format!(
                        "{verb} of {len} byte{} at {address:#x} goes {} byte{} past the end of the {}-byte block at {start:#x} (allocated in {})",
                        if len == 1 { "" } else { "s" },
                        address + len - end,
                        if address + len - end == 1 { "" } else { "s" },
                        block.size,
                        describe(&block.site)
                    ));
                }
                let offset = address - start;
                let (size, site) = (block.size, block.site.clone());
                let block = state.live.get_mut(&start).expect("just seen");
                if let Some(bits) = &mut block.init {
                    if write {
                        set_bits(bits, offset, len);
                    } else if let Some(first) = first_unset(bits, offset, len) {
                        return Err(format!("read of uninitialized memory: byte {first} of the {size}-byte block at {start:#x} (allocated in {}) was never written", describe(&site)));
                    }
                }
                return Ok(());
            }
            // just after a block
            if address - end < NEAR {
                return Err(format!("{verb} of {len} byte{} at {address:#x} is {} byte{} after the end of the {}-byte block at {start:#x} (allocated in {})", if len == 1 { "" } else { "s" }, address - end, if address - end == 1 { "" } else { "s" }, block.size, describe(&block.site)));
            }
        }
        // just before the next block
        if let Some((&next, block)) = state.live.range(address..).next() {
            if next - address <= NEAR && next != address {
                return Err(format!("{verb} of {len} byte{} at {address:#x} is {} byte{} before the {}-byte block at {next:#x} (allocated in {})", if len == 1 { "" } else { "s" }, next - address, if next - address == 1 { "" } else { "s" }, block.size, describe(&block.site)));
            }
        }
        // inside a block that was freed
        if let Some((&start, freed)) = state.freed.range(..=address).next_back() {
            if address < start + freed.size.max(1) {
                return Err(format!(
                    "{verb} of {len} byte{} at {address:#x} is inside a block of {} bytes that was freed (use after free); it was allocated in {} and freed in {}",
                    if len == 1 { "" } else { "s" },
                    freed.size,
                    describe(&freed.alloc),
                    describe(&freed.freed_at)
                ));
            }
        }
        Ok(())
    }

    /// The program gave `address` to something the heap cannot see into (a C function, a host function): the bytes of the block it is in may be
    /// written there, so it is not asked about uninitialized reads any more.
    pub fn escape_containing(&self, address: usize) {
        let mut state = self.state.lock();
        if let Some(start) = state.containing(address) {
            if let Some(block) = state.live.get_mut(&start) {
                block.init = None;
            }
        }
    }

    /// `len` bytes at `address` were written by something that is not a load or a store of the program (`memcpy`).
    pub fn mark_init(&self, address: usize, len: usize) {
        let mut state = self.state.lock();
        if let Some(start) = state.containing(address) {
            if let Some(Block { init: Some(bits), size, .. }) = state.live.get_mut(&start) {
                let offset = address - start;
                set_bits(bits, offset, len.min(*size - offset));
            }
        }
    }

    pub fn tracking_sites(&self) -> bool {
        self.sites.load(Ordering::Relaxed)
    }

    fn site(&self) -> Site {
        if !self.tracking_sites() {
            return Site::Unknown;
        }
        match SITE.with(|s| s.borrow_mut().take()) {
            Some(backtrace) => Site::Vm(backtrace),
            None => Site::Native(native_stack()),
        }
    }

    /// The name of this thread, shared (made once per thread: a block records it on every allocation).
    fn thread() -> Option<Arc<str>> {
        thread_local! {
            static NAME: Option<Arc<str>> = std::thread::current().name().map(Arc::from);
        }
        NAME.with(Clone::clone)
    }

    fn thread_name() -> Option<String> {
        Heap::thread().map(|n| n.to_string())
    }

    fn record(&self, address: usize, size: usize) {
        self.record_init(address, size, false);
    }

    /// `zeroed`: the block starts written (`calloc`); else, when checking, none of its bytes are.
    fn record_init(&self, address: usize, size: usize, zeroed: bool) {
        let site = self.site();
        self.allocations.fetch_add(1, Ordering::Relaxed);
        let live = self.live_bytes.fetch_add(size, Ordering::Relaxed) + size;
        self.peak_bytes.fetch_max(live, Ordering::Relaxed);
        let init = self.checking().then(|| vec![if zeroed { u64::MAX } else { 0 }; size.div_ceil(64)]);
        let mut state = self.state.lock();
        // a freed block that this address was is a block of the past once it is allocated again
        if !state.freed.is_empty() {
            while let Some((&a, _)) = state.freed.range(address..address + size.max(1)).next() {
                state.freed.remove(&a);
            }
            if let Some((&start, f)) = state.freed.range(..address).next_back() {
                if start + f.size.max(1) > address {
                    state.freed.remove(&start);
                }
            }
        }
        state.live.insert(address, Block { size, site, thread: Heap::thread(), init });
    }

    fn bad(&self, state: &mut State, kind: BadKind, address: usize) {
        let site = self.site();
        state.bad.push(BadFree { kind, address, site, thread: Heap::thread_name() });
    }

    pub fn malloc(&self, size: usize) -> *mut c_void {
        // SAFETY: plain allocation
        let p = unsafe { mi::mi_malloc(size) };
        if !p.is_null() {
            self.record(p as usize, size);
        }
        p
    }

    pub fn calloc(&self, count: usize, size: usize) -> *mut c_void {
        let Some(total) = count.checked_mul(size) else { return std::ptr::null_mut() };
        // SAFETY: plain allocation
        let p = unsafe { mi::mi_zalloc(total) };
        if !p.is_null() {
            self.record_init(p as usize, total, true);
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
            self.record(p as usize, size);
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

    pub fn free(&self, p: *mut c_void) {
        if p.is_null() {
            return;
        }
        let address = p as usize;
        let mut state = self.state.lock();
        match state.live.remove(&address) {
            Some(block) => {
                self.frees.fetch_add(1, Ordering::Relaxed);
                self.live_bytes.fetch_sub(block.size, Ordering::Relaxed);
                // where it was freed, for the message of a use after free (only when checking: the capture costs)
                let freed_at = if self.checking() { self.site() } else { Site::Unknown };
                state.remember_freed(address, block, freed_at);
                drop(state);
                // SAFETY: the block was made by this heap and is not freed yet (it was in the map)
                unsafe { mi::mi_free(p) };
            }
            None => {
                let kind = if state.freed.contains_key(&address) {
                    BadKind::DoubleFree
                } else if state.containing(address).is_some() {
                    BadKind::InteriorFree
                } else if libc_owns(p) {
                    // a C library's allocation (`strdup`, `getline`...) that the program frees with `free`: the system's allocator says it is its own,
                    // so it is its to free (it is not tracked: what a library allocates and forgets is not seen)
                    self.foreign_frees.fetch_add(1, Ordering::Relaxed);
                    drop(state);
                    // SAFETY: the system's allocator confirmed the block is its own and live
                    unsafe { libc::free(p) };
                    return;
                } else {
                    BadKind::UnknownFree
                };
                self.bad(&mut state, kind, address);
            }
        }
    }

    pub fn realloc(&self, p: *mut c_void, size: usize) -> *mut c_void {
        if p.is_null() {
            return self.malloc(size);
        }
        let address = p as usize;
        let mut state = self.state.lock();
        let Some(old) = state.live.get(&address).map(|b| b.size) else {
            self.bad(&mut state, BadKind::UnknownRealloc, address);
            return std::ptr::null_mut();
        };
        // SAFETY: a live block of this heap
        let moved = unsafe { mi::mi_realloc(p, size) };
        if moved.is_null() {
            return moved;
        }
        let mut block = state.live.remove(&address).expect("just seen");
        // the bytes that were written stay written; the new ones are not
        if let Some(bits) = &mut block.init {
            bits.resize(size.div_ceil(64), 0);
            // bits past the new end are cleared
            if size % 64 != 0 {
                if let Some(last) = bits.last_mut() {
                    *last &= (1u64 << (size % 64)) - 1;
                }
            }
        }
        block.size = size;
        if moved as usize != address {
            let freed_at = if self.checking() { self.site() } else { Site::Unknown };
            let gone = Block { size: old, site: block.site.clone(), thread: block.thread.clone(), init: None };
            state.remember_freed(address, gone, freed_at);
        }
        state.freed.remove(&(moved as usize));
        state.live.insert(moved as usize, block);
        drop(state);
        self.live_bytes.fetch_add(size, Ordering::Relaxed);
        self.live_bytes.fetch_sub(old, Ordering::Relaxed);
        self.peak_bytes.fetch_max(self.live_bytes.load(Ordering::Relaxed), Ordering::Relaxed);
        moved
    }

    /// Takes the live block at `address` out of the VM's accounts: it is the host's now (not a leak), to be freed with [`OwnedBlock`].
    pub fn adopt(self: &Arc<Self>, address: usize) -> Result<OwnedBlock, String> {
        let mut state = self.state.lock();
        let block = state.live.remove(&address).ok_or_else(|| format!("{address:#x} is not the start of a block of the VM's heap that is still live"))?;
        self.live_bytes.fetch_sub(block.size, Ordering::Relaxed);
        Ok(OwnedBlock { ptr: address as *mut u8, len: block.size, heap: self.clone() })
    }

    pub fn stats(&self) -> Stats {
        let state = self.state.lock();
        Stats {
            allocations: self.allocations.load(Ordering::Relaxed),
            frees: self.frees.load(Ordering::Relaxed),
            live_blocks: state.live.len(),
            live_bytes: self.live_bytes.load(Ordering::Relaxed),
            peak_bytes: self.peak_bytes.load(Ordering::Relaxed),
            foreign_frees: self.foreign_frees.load(Ordering::Relaxed),
        }
    }

    /// What is wrong with the heap right now: the blocks still live, and the bad frees so far.
    pub fn report(&self) -> Report {
        let state = self.state.lock();
        let mut leaks: Vec<Leak> = state.live.iter().map(|(a, b)| Leak { address: *a, size: b.size, site: b.site.clone(), thread: b.thread.as_ref().map(|n| n.to_string()) }).collect();
        leaks.sort_by(|a, b| b.size.cmp(&a.size).then(a.address.cmp(&b.address)));
        let bad = state.bad.iter().map(|b| BadFree { kind: b.kind, address: b.address, site: b.site.clone(), thread: b.thread.clone() }).collect();
        drop(state);
        Report { leaks, bad, stats: self.stats() }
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
            let element = self.offset + index.iter().zip(&self.strides).map(|(i, s)| i * s).sum::<i64>();
            let at = self.aligned_offset as i64 + element * self.elem_bytes as i64;
            match usize::try_from(at).ok().and_then(|at| data.get(at..at + self.elem_bytes)) {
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

pub struct Leak {
    pub address: usize,
    pub size: usize,
    pub site: Site,
    pub thread: Option<String>,
}

/// What the heap found: leaks, bad frees, and the counters.
pub struct Report {
    pub leaks: Vec<Leak>,
    pub bad: Vec<BadFree>,
    pub stats: Stats,
}

impl Report {
    /// Nothing to say.
    pub fn is_clean(&self) -> bool {
        self.leaks.is_empty() && self.bad.is_empty()
    }

    pub fn leaked_bytes(&self) -> usize {
        self.leaks.iter().map(|l| l.size).sum()
    }

    /// The report as text: a line of totals, then each place that leaked (the blocks allocated at the same place together) and each bad free, with
    /// the stack, the source line and the values at the place.
    pub fn render(&self) -> String {
        let mut out = String::new();
        let leaked = self.leaked_bytes();
        out.push_str(&format!(
            "memory: {} block{} ({} byte{}) never freed, {} bad free{} — {} allocation{}, {} free{}, peak {} bytes\n",
            self.leaks.len(),
            if self.leaks.len() == 1 { "" } else { "s" },
            leaked,
            if leaked == 1 { "" } else { "s" },
            self.bad.len(),
            if self.bad.len() == 1 { "" } else { "s" },
            self.stats.allocations,
            if self.stats.allocations == 1 { "" } else { "s" },
            self.stats.frees,
            if self.stats.frees == 1 { "" } else { "s" },
            self.stats.peak_bytes
        ));
        // the blocks allocated at the same place are one entry
        let mut groups: Vec<(Vec<(String, OpId)>, usize, usize, &Leak)> = Vec::new();
        let mut native: Vec<(Vec<usize>, usize, usize, &Leak)> = Vec::new();
        let mut unknown = (0usize, 0usize);
        for leak in &self.leaks {
            match &leak.site {
                Site::Vm(bt) => {
                    let key: Vec<(String, OpId)> = bt.frames.iter().map(|f| (f.function.clone(), f.op)).collect();
                    match groups.iter_mut().find(|g| g.0 == key) {
                        Some(g) => {
                            g.1 += 1;
                            g.2 += leak.size;
                        }
                        None => groups.push((key, 1, leak.size, leak)),
                    }
                }
                Site::Native(addrs) => match native.iter_mut().find(|g| g.0 == *addrs) {
                    Some(g) => {
                        g.1 += 1;
                        g.2 += leak.size;
                    }
                    None => native.push((addrs.clone(), 1, leak.size, leak)),
                },
                Site::Unknown => {
                    unknown.0 += 1;
                    unknown.1 += leak.size;
                }
            }
        }
        let plural = |n: usize, one: &str, many: &str| if n == 1 { one.to_owned() } else { many.to_owned() };
        // the threads that allocated at one place, when it is more than one
        let threads_of = |same: &dyn Fn(&Leak) -> bool| -> String {
            let mut names: Vec<String> = self.leaks.iter().filter(|l| same(l)).map(|l| l.thread.clone().unwrap_or_else(|| "?".into())).collect();
            names.sort();
            names.dedup();
            if names.len() < 2 {
                return String::new();
            }
            let shown: Vec<&str> = names.iter().take(4).map(String::as_str).collect();
            format!(" (threads: {}{})", shown.join(", "), if names.len() > 4 { ", …" } else { "" })
        };
        for (key, count, bytes, leak) in &groups {
            let Site::Vm(bt) = &leak.site else { continue };
            let same = |l: &Leak| matches!(&l.site, Site::Vm(b) if b.frames.iter().map(|f| (f.function.clone(), f.op)).eq(key.iter().cloned()));
            let message = format!("{count} block{} ({bytes} byte{}) allocated here and never freed{}", plural(*count, "", "s"), plural(*bytes, "", "s"), threads_of(&same));
            out.push_str(&render_trace(bt.to_stack_trace(&message), leak.thread.as_deref()));
        }
        for (addrs, count, bytes, leak) in &native {
            let same = |l: &Leak| matches!(&l.site, Site::Native(a) if a == addrs);
            let message = format!("{count} block{} ({bytes} byte{}) allocated by native code and never freed{}", plural(*count, "", "s"), plural(*bytes, "", "s"), threads_of(&same));
            out.push_str(&render_trace(native_trace(&message, addrs), leak.thread.as_deref()));
        }
        if unknown.0 > 0 {
            out.push_str(&format!("{} block{} ({} bytes) never freed, allocated at an unknown place (site tracking is off)\n", unknown.0, plural(unknown.0, "", "s"), unknown.1));
        }
        for bad in &self.bad {
            let what = match bad.kind {
                BadKind::DoubleFree => format!("free of {:#x}, which was already freed (ignored)", bad.address),
                BadKind::InteriorFree => format!("free of {:#x}, which is inside a block and not its start (ignored)", bad.address),
                BadKind::UnknownFree => format!("free of {:#x}, which no allocator of this process knows (ignored)", bad.address),
                BadKind::UnknownRealloc => format!("realloc of {:#x}, which is not a live block of this heap (ignored)", bad.address),
            };
            let trace = match &bad.site {
                Site::Vm(bt) => bt.to_stack_trace(&what),
                Site::Native(addrs) => native_trace(&what, addrs),
                Site::Unknown => StackTrace::new(what.as_str()),
            };
            out.push_str(&render_trace(trace, bad.thread.as_deref()));
        }
        out
    }
}

fn native_trace(message: &str, addresses: &[usize]) -> StackTrace {
    let mut trace = StackTrace::new(message);
    let mut started = false;
    for &a in addresses {
        let name = symbolize(a);
        // the heap's own frames and libffi's closure are not where the program allocated
        if !started && (name.contains("ffi_closure") || name.contains("heap_entry") || name.contains("4heap") || name.contains("dark_lang_dil2vm4heap")) {
            continue;
        }
        started = true;
        // where the host called the VM is where the program's frames end
        if name.contains("Vm4call") || name.contains("Vm11call_traced") {
            trace = trace.frame(Frame::new("‹the host called the VM here›"));
            break;
        }
        trace = trace.frame(Frame::new(name.as_str()));
    }
    trace
}

fn render_trace(trace: StackTrace, thread: Option<&str>) -> String {
    let info = match thread {
        Some(name) => ThreadInfo::named(name.to_owned()),
        None => ThreadInfo::new(),
    };
    let mut text = thread_to_string(&Thread::new(info, trace), &StackTraceOptions::default(), &RendererConfig::default());
    if !text.ends_with('\n') {
        text.push('\n');
    }
    text.push('\n');
    text
}
