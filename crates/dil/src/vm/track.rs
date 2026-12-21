//! The record of blocks of memory, apart from whoever allocates them: a [`Tracker`] is told about a block when it is made (`track(address, size)`) and
//! when it goes (`untrack(address)`), and answers what is wrong: the blocks never freed (with the stack of their allocation), frees that make no sense
//! (twice, into the middle of a block, of what nobody made), and, when checking is on, accesses outside a block, after it was freed, or of bytes never
//! written. It never allocates or frees anything itself, so any allocator can use it: the VM's [`Heap`](super::heap::Heap) does, over mimalloc, and so
//! can a host that wants the same report for its own memory.
//!
//! ```ignore
//! let tracker = Tracker::new();
//! let p = my_alloc(64);
//! tracker.track(p as usize, 64);
//! match tracker.untrack(p as usize) {
//!     Ok(size) => my_free(p),                    // a block it knew: free it
//!     Err(kind) => tracker.record_bad(kind, p as usize), // a free that makes no sense: recorded, free nothing
//! }
//! println!("{}", tracker.report().render());     // what was never freed, and the bad frees
//! ```
//!
//! Where a block was allocated is the VM's call stack when the interpreter said so with `set_site` just before (the heap does), else the machine
//! stack of the calling thread.

use std::{
    cell::RefCell,
    collections::{BTreeMap, VecDeque},
    ffi::c_void,
    hash::{Hash, Hasher},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use dark_lang_adt::map::FastSet;
use dark_lang_diagnostics::{
    config::RendererConfig,
    stacktrace::{Frame, StackTrace, StackTraceOptions, Thread, ThreadInfo, thread_to_string},
};
use parking_lot::Mutex;

use super::backtrace::Backtrace;
use crate::parser::ir::ids::OpId;

/// Where a block was allocated. A stack is kept once, and shared by every record made there ([`Sites`]).
#[derive(Clone)]
pub enum Site {
    /// By the VM's code: its call stack.
    Vm(Arc<Backtrace>),
    /// By native code (the JIT, a C library calling in): the machine addresses of its stack.
    Native(Arc<[usize]>),
    Unknown,
}

/// A stack as it was captured, before it is looked up in [`Sites`].
enum Captured {
    Vm(Backtrace),
    Native(Vec<usize>),
    Unknown,
}

/// A stack of the VM as a key: the places its frames are at. (A site holds no values, so two stacks at the same places say the same.)
struct VmSite(Arc<Backtrace>);

impl VmSite {
    fn places(&self) -> impl Iterator<Item = (usize, OpId, OpId, bool)> + '_ {
        self.0.frames.iter().map(|f| {
            let unit = f.unit.as_ref().map_or(0, |u| Arc::as_ptr(&u.0) as usize);
            (unit, f.func, f.op, f.native)
        })
    }
}

impl PartialEq for VmSite {
    fn eq(&self, other: &VmSite) -> bool {
        self.places().eq(other.places())
    }
}

impl Eq for VmSite {}

impl Hash for VmSite {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize(self.0.frames.len());
        for place in self.places() {
            place.hash(state);
        }
    }
}

/// The fewest stacks [`Sites`] holds before it looks for ones nothing refers to.
const SWEEP_AT: usize = 1024;

/// The stacks the records refer to, each once. Those that nothing refers to any more are dropped when the table has doubled since the last look.
#[derive(Default)]
struct Sites {
    vm: FastSet<VmSite>,
    native: FastSet<Arc<[usize]>>,
    sweep_at: usize,
}

impl Sites {
    fn intern(&mut self, captured: Captured) -> Site {
        if self.vm.len() + self.native.len() >= self.sweep_at.max(SWEEP_AT) {
            self.vm.retain(|s| Arc::strong_count(&s.0) > 1);
            self.native.retain(|s| Arc::strong_count(s) > 1);
            self.sweep_at = 2 * (self.vm.len() + self.native.len());
        }
        match captured {
            Captured::Vm(backtrace) => {
                let new = VmSite(Arc::new(backtrace));
                if let Some(held) = self.vm.get(&new) {
                    return Site::Vm(held.0.clone());
                }
                let site = new.0.clone();
                self.vm.insert(new);
                Site::Vm(site)
            }
            Captured::Native(addresses) => {
                if let Some(held) = self.native.get(addresses.as_slice()) {
                    return Site::Native(held.clone());
                }
                let site: Arc<[usize]> = addresses.into();
                self.native.insert(site.clone());
                Site::Native(site)
            }
            Captured::Unknown => Site::Unknown,
        }
    }
}

struct Block {
    size: usize,
    site: Site,
    thread: Option<Arc<str>>,
    /// With memory checking on: one bit for each byte, set once the byte has been written (`None`: not tracked, every byte counts as written).
    init: Option<Init>,
    /// The number of allocations when the block was made (what a call that stops is compared with to tell its blocks).
    seq: u64,
    /// Why the call that made it stopped (a panic, an error), when it did: the block is then leaked by the stop and not by the program.
    stopped: Option<Arc<str>>,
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
    sites: Sites,
}

const REMEMBERED: usize = 1 << 16;

impl State {
    fn remember_freed(&mut self, address: usize, block: Block, freed_at: Site) {
        if self
            .freed
            .insert(
                address,
                Freed {
                    size: block.size,
                    alloc: block.site,
                    freed_at,
                },
            )
            .is_none()
        {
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
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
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

/// The machine addresses of the calling stack: the return addresses along the chain of frame pointers on aarch64 and x86-64 (where JIT code may
/// have no unwind tables registered, as on macOS, so the system's unwinder skips it; the frame pointer chain, which the ABIs keep, does not). The
/// chain is followed only inside this thread's own stack, so reading it needs no care. Elsewhere (s390x, which keeps no chain unless all code is
/// built with its backchain) it is the system's unwinder, which on Linux finds JIT code too: ORC registers its unwind tables.
#[inline(never)]
pub fn native_stack() -> Vec<usize> {
    native_stack_of(MAX_FRAMES)
}

/// The frames a stack is kept to: enough to reach the JIT function an allocation was made in and the VM's frames under it.
const MAX_FRAMES: usize = 40;

/// The most frames a capture can hold (a trap keeps this many; an allocation, which is far more often, keeps [`MAX_FRAMES`]).
const DEEP_FRAMES: usize = 128;

/// [`native_stack`], to at most `limit` frames (at most `DEEP_FRAMES`).
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(never)]
pub fn native_stack_of(limit: usize) -> Vec<usize> {
    unwound(limit)
}

/// The return addresses the unwinder finds above this call (each frame's place in its caller, as the frame pointer walk gives).
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(never)]
fn unwound(limit: usize) -> Vec<usize> {
    use std::ffi::c_int;
    // the reasons `_Unwind_Backtrace`'s callback gives: go on, or stop
    const NO_REASON: c_int = 0;
    const END_OF_STACK: c_int = 5;
    #[repr(C)]
    struct Context {
        _opaque: [u8; 0],
    }
    unsafe extern "C" {
        fn _Unwind_Backtrace(trace: extern "C" fn(*mut Context, *mut c_void) -> c_int, data: *mut c_void) -> c_int;
        fn _Unwind_GetIP(context: *mut Context) -> usize;
    }
    struct Walk {
        found: [usize; DEEP_FRAMES],
        count: usize,
        limit: usize,
        // the frames of this function and of `native_stack_of`, which the frame pointer walk does not give either
        skip: usize,
    }
    extern "C" fn step(context: *mut Context, data: *mut c_void) -> c_int {
        // SAFETY: `data` is the `Walk` below, alive through `_Unwind_Backtrace`; the context is the unwinder's
        let (walk, ip) = unsafe { (&mut *(data as *mut Walk), _Unwind_GetIP(context)) };
        if ip == 0 {
            return END_OF_STACK;
        }
        if walk.skip > 0 {
            walk.skip -= 1;
            return NO_REASON;
        }
        walk.found[walk.count] = ip;
        walk.count += 1;
        if walk.count >= walk.limit { END_OF_STACK } else { NO_REASON }
    }
    let mut walk = Walk { found: [0; DEEP_FRAMES], count: 0, limit: limit.min(DEEP_FRAMES), skip: 2 };
    if walk.limit == 0 {
        return Vec::new();
    }
    // SAFETY: the callback only writes `walk`, within its bounds
    unsafe { _Unwind_Backtrace(step, &mut walk as *mut Walk as *mut c_void) };
    walk.found[..walk.count].to_vec()
}

/// [`native_stack`], to at most `limit` frames (at most `DEEP_FRAMES`).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(never)]
pub fn native_stack_of(limit: usize) -> Vec<usize> {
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
    let Some((low, high)) = stack_bounds() else {
        return Vec::new();
    };
    // (collected on the stack, then one allocation of the exact size: the capture is on the path of every allocation)
    let mut found = [0usize; DEEP_FRAMES];
    let mut count = 0;
    for _ in 0..limit.min(DEEP_FRAMES) {
        // a frame is two words inside the stack, aligned
        if frame % 8 != 0 || frame < low || frame + 16 > high {
            break;
        }
        // SAFETY: the two words are inside this thread's stack (checked above)
        let (next, ret) = unsafe { (*(frame as *const usize), *((frame + 8) as *const usize)) };
        if ret == 0 {
            break;
        }
        found[count] = ret;
        count += 1;
        // the chain goes up the stack
        if next <= frame {
            break;
        }
        frame = next;
    }
    found[..count].to_vec()
}

/// Whether any heap is checking accesses (the check in `memory::load` and `store` costs nothing while none is).
static ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The tracker whose checks the program running on this thread is under.
    static CHECKED: RefCell<Option<Arc<Tracker>>> = const { RefCell::new(None) };
}

/// While alive, the accesses of the program on this thread are checked against the tracker.
pub(super) struct CheckGuard(Option<Arc<Tracker>>);

pub(super) fn enter_check(tracker: &Arc<Tracker>) -> CheckGuard {
    CheckGuard(CHECKED.with(|c| c.borrow_mut().replace(tracker.clone())))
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
        Some(tracker) => tracker.check(address, len, write),
        None => Ok(()),
    })
}

/// The mask of bits `lo..hi` of a word (`hi` up to 64).
fn mask_of(lo: usize, hi: usize) -> u64 {
    let width = hi - lo;
    (if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }) << lo
}

/// The words `start..start + len` (in bits) touches, each with the mask of the bits in it.
fn spans(start: usize, len: usize) -> impl Iterator<Item = (usize, u64)> {
    let end = start + len;
    (start / 64..end.div_ceil(64)).map(move |w| {
        (
            w,
            mask_of(start.max(w * 64) - w * 64, end.min(w * 64 + 64) - w * 64),
        )
    })
}

/// The bytes of a block that have been written, one bit each. A small block keeps them in its entry; a big one in words that threads share (the check
/// of native code sets and reads them without the lock, from [`Tracker::cache_hit`]).
enum Init {
    Small(smallvec::SmallVec<[u64; 2]>),
    Big(Arc<[AtomicU64]>),
}

/// Up to this many words (bytes / 64) the bits are in the entry.
const SMALL_WORDS: usize = 2;

impl Init {
    fn new(size: usize, written: bool) -> Init {
        let words = size.div_ceil(64);
        let fill = if written { u64::MAX } else { 0 };
        if words <= SMALL_WORDS {
            Init::Small(smallvec::smallvec![fill; words])
        } else {
            Init::Big((0..words).map(|_| AtomicU64::new(fill)).collect())
        }
    }

    fn set(&mut self, start: usize, len: usize) {
        match self {
            Init::Small(words) => {
                for (w, mask) in spans(start, len) {
                    if let Some(word) = words.get_mut(w) {
                        *word |= mask;
                    }
                }
            }
            Init::Big(words) => set_shared(words, start, len),
        }
    }

    /// The offset of the first byte of `start..start + len` that was never written.
    fn first_unset(&self, start: usize, len: usize) -> Option<usize> {
        let word = |w: usize| match self {
            Init::Small(words) => words.get(w).copied(),
            Init::Big(words) => words.get(w).map(|x| x.load(Ordering::Relaxed)),
        };
        for (w, mask) in spans(start, len) {
            let have = word(w).unwrap_or(0);
            let missing = mask & !have;
            if missing != 0 {
                return Some(w * 64 + missing.trailing_zeros() as usize);
            }
        }
        None
    }

    /// The bits for a block of `size` bytes: the ones set stay, the new ones are not, those past the end are cleared.
    fn resized(&self, size: usize) -> Init {
        let words: Vec<u64> = match self {
            Init::Small(words) => words.to_vec(),
            Init::Big(words) => words.iter().map(|x| x.load(Ordering::Relaxed)).collect(),
        };
        let mut words = words;
        words.resize(size.div_ceil(64), 0);
        if size % 64 != 0 {
            if let Some(last) = words.last_mut() {
                *last &= (1u64 << (size % 64)) - 1;
            }
        }
        if words.len() <= SMALL_WORDS {
            Init::Small(words.into_iter().collect())
        } else {
            Init::Big(words.into_iter().map(AtomicU64::new).collect())
        }
    }
}

fn set_shared(words: &[AtomicU64], start: usize, len: usize) {
    for (w, mask) in spans(start, len) {
        if let Some(word) = words.get(w) {
            word.fetch_or(mask, Ordering::Relaxed);
        }
    }
}

fn first_unset_shared(words: &[AtomicU64], start: usize, len: usize) -> Option<usize> {
    for (w, mask) in spans(start, len) {
        let have = words.get(w).map_or(0, |x| x.load(Ordering::Relaxed));
        let missing = mask & !have;
        if missing != 0 {
            return Some(w * 64 + missing.trailing_zeros() as usize);
        }
    }
    None
}

/// A site in a few words: the innermost functions with their lines.
pub fn describe_site(site: &Site) -> String {
    match site {
        Site::Vm(trace) => {
            let frames: Vec<String> = trace
                .frames
                .iter()
                .filter(|f| !f.native)
                .take(3)
                .map(|f| match f.located() {
                    Some(p) => format!("@{} line {}", f.function, p.line + 1),
                    None => format!("@{}", f.function),
                })
                .collect();
            frames.join(" ← ")
        }
        Site::Native(addresses) => addresses
            .iter()
            .map(|a| symbolize(*a))
            // (the function the JIT made, as a name: the machine offset in it says nothing to the one who wrote the program)
            .find(|n| n.starts_with('@'))
            .map(|n| n.split(" (native").next().unwrap_or(&n).to_owned())
            .unwrap_or_else(|| "native code".to_owned()),
        Site::Unknown => "an unknown place".to_owned(),
    }
}

static NATIVE_SYMBOLS: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

/// Tells the heap where a native function starts, so that a native stack can be shown with names (the JIT does it for what it compiles).
pub fn register_native(name: &str, address: usize) {
    let mut symbols = NATIVE_SYMBOLS.lock();
    // (code the JIT freed and a later one took the place of is not what the old name says)
    symbols.retain(|(a, _)| *a != address);
    symbols.push((address, name.to_owned()));
}

/// The code at these addresses is gone (the JIT that made it was dropped): the names are no longer true.
pub fn unregister_native(addresses: &[usize]) {
    NATIVE_SYMBOLS.lock().retain(|(a, _)| !addresses.contains(a));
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
        if let Some((start, name)) = symbols
            .iter()
            .filter(|(s, _)| *s <= address && address - *s < (1 << 20))
            .max_by_key(|(s, _)| *s)
        {
            return format!("@{name} (native, +{:#x})", address - start);
        }
    }
    // SAFETY: `dladdr` only reads the loader's tables
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(address as *const c_void, &mut info) != 0 && !info.dli_sname.is_null() {
            let name = std::ffi::CStr::from_ptr(info.dli_sname).to_string_lossy();
            return format!(
                "{name} (native, +{:#x})",
                address.wrapping_sub(info.dli_saddr as usize)
            );
        }
    }
    format!("{address:#x} (native)")
}

/// A refused access of native code, with the machine addresses of the stack it was made from.
#[derive(Clone, Debug)]
pub struct Fault {
    pub message: String,
    pub stack: Vec<usize>,
}

impl Fault {
    /// The message with the stack of native frames under it, in the shape of the other stack traces.
    pub fn render(&self) -> String {
        render_trace(
            native_trace(&self.message, &self.stack),
            Tracker::thread().as_deref(),
        )
    }
}

/// A live block, for a screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveBlock {
    pub address: usize,
    pub size: usize,
    /// Where it was made, in a few words.
    pub site: String,
    pub thread: Option<String>,
}

/// The record of blocks: see the module's documentation.
pub struct Tracker {
    state: Mutex<State>,
    /// Tells this tracker from another in the per-thread cache of answers (`remember`).
    id: u64,
    /// Counts the changes that make a remembered answer wrong (a block freed, resized or given away).
    epoch: AtomicU64,
    /// Record where each block is allocated (the VM stack or the native one); off, only the counters and the live blocks are kept.
    sites: AtomicBool,
    /// Check every access of the program against the blocks (see [`Tracker::check`]).
    checking: AtomicBool,
    allocations: AtomicU64,
    frees: AtomicU64,
    foreign_frees: AtomicU64,
    live_blocks: AtomicUsize,
    live_bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
}

impl Default for Tracker {
    fn default() -> Self {
        static IDS: AtomicU64 = AtomicU64::new(1);
        Tracker {
            state: Mutex::new(State::default()),
            id: IDS.fetch_add(1, Ordering::Relaxed),
            epoch: AtomicU64::new(0),
            sites: AtomicBool::new(true),
            checking: AtomicBool::new(false),
            allocations: AtomicU64::new(0),
            frees: AtomicU64::new(0),
            foreign_frees: AtomicU64::new(0),
            live_blocks: AtomicUsize::new(0),
            live_bytes: AtomicUsize::new(0),
            peak_bytes: AtomicUsize::new(0),
        }
    }
}

impl Tracker {
    pub fn new() -> Arc<Tracker> {
        Arc::new(Tracker::default())
    }

    /// Whether the site of each allocation is recorded (on by default).
    pub fn set_sites(&self, on: bool) {
        self.sites.store(on, Ordering::Relaxed);
    }

    pub fn tracking_sites(&self) -> bool {
        self.sites.load(Ordering::Relaxed)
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

    /// Strictly checks whether `[address, address + len)` lies completely within a live heap allocation.
    ///
    /// Returns:
    /// - `Ok(true)` if `[address, address + len)` fits inside a live heap block,
    /// - `Err(...)` if the address starts in a live block but overflows it, or lies in a freed block,
    /// - `Ok(false)` if the address is outside all tracked heap blocks (e.g. runtime static data or invalid).
    pub fn contains_live(&self, address: usize, len: usize) -> Result<bool, String> {
        let Some(end_req) = address.checked_add(len) else {
            return Err(format!("pointer read of {len} bytes at {address:#x} overflows address space"));
        };
        let state = self.state.lock();
        if let Some((&start, block)) = state.live.range(..=address).next_back() {
            let end = start.saturating_add(block.size);
            if address < end || (len == 0 && address == start) {
                if end_req <= end {
                    return Ok(true);
                }
                return Err(format!(
                    "compile-time pointer read of {len} byte(s) at {address:#x} goes {} byte(s) past the end of its {}-byte VM allocation at {start:#x} (allocated in {})",
                    end_req - end,
                    block.size,
                    describe_site(&block.site)
                ));
            }
        }
        if let Some((&start, freed)) = state.freed.range(..=address).next_back() {
            if address < start.saturating_add(freed.size.max(1)) {
                return Err(format!(
                    "dangling compile-time pointer at {address:#x}: references a {}-byte block allocated in {} and already freed in {}",
                    freed.size,
                    describe_site(&freed.alloc),
                    describe_site(&freed.freed_at)
                ));
            }
        }
        Ok(false)
    }

    /// The program is about to read or write `len` bytes at `address`: an error message when that is a use after free, goes beyond a block (or
    /// comes just before or after one), or reads bytes of a block that were never written. An address that is none of the heap's (the stack, static
    /// data, a C library's memory) is not judged. A write marks its bytes as written.
    pub fn check(&self, address: usize, len: usize, write: bool) -> Result<(), String> {
        self.check_reading(address, len, write, true)
    }

    /// [`Tracker::check`] for native code. The bytes a C function wrote are known because the code says which calls to such functions it makes
    /// (`__internal_dark_escape`, before the call, like the interpreter does).
    pub fn check_native(&self, address: usize, len: usize, write: bool) -> Result<(), String> {
        if self.cache_hit(address, len.max(1), write) {
            return Ok(());
        }
        self.check_reading(address, len, write, true)
    }

    /// Whether the access is to a block this thread was told about by the last answers, which nothing has changed since: no lock, no search. A write sets
    /// its bits, a read looks at them; a read of bytes not written is left to the full check, which says what is wrong.
    #[inline]
    fn cache_hit(&self, address: usize, len: usize, write: bool) -> bool {
        CACHE.with(|cache| {
            let cache = cache.borrow();
            for entry in cache.iter().flatten() {
                if entry.tracker == self.id
                    && address >= entry.start
                    && address + len <= entry.end
                    && entry.epoch == self.epoch.load(Ordering::Relaxed)
                {
                    return match &entry.bits {
                        None => true,
                        Some(words) if write => {
                            set_shared(words, address - entry.start, len);
                            true
                        }
                        Some(words) => {
                            first_unset_shared(words, address - entry.start, len).is_none()
                        }
                    };
                }
            }
            false
        })
    }

    fn check_reading(
        &self,
        address: usize,
        len: usize,
        write: bool,
        uninitialized: bool,
    ) -> Result<(), String> {
        const NEAR: usize = 16;
        let len = len.max(1);
        let verb = if write { "write" } else { "read" };
        let mut guard = self.state.lock();
        let state = &mut *guard;
        let describe = |site: &Site| describe_site(site);
        // inside a live block (or past its end): the block is looked at where it is, and what is only for a message is made only for one
        if let Some((&start, block)) = state.live.range_mut(..=address).next_back() {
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
                if let Some(bits) = &mut block.init {
                    if write {
                        bits.set(offset, len);
                    } else if let Some(first) = uninitialized
                        .then(|| bits.first_unset(offset, len))
                        .flatten()
                    {
                        return Err(format!(
                            "read of uninitialized memory: byte {first} of the {}-byte block at {start:#x} (allocated in {}) was never written",
                            block.size,
                            describe(&block.site)
                        ));
                    }
                }
                // native code asks again for the same block at the next access: the next thing it asks is answered without the lock
                if uninitialized {
                    match &block.init {
                        None => remember(
                            self.id,
                            self.epoch.load(Ordering::Relaxed),
                            start,
                            end,
                            None,
                        ),
                        Some(Init::Big(words)) => remember(
                            self.id,
                            self.epoch.load(Ordering::Relaxed),
                            start,
                            end,
                            Some(words.clone()),
                        ),
                        Some(Init::Small(_)) => {}
                    }
                }
                return Ok(());
            }
            // just after a block
            if address - end < NEAR {
                return Err(format!(
                    "{verb} of {len} byte{} at {address:#x} is {} byte{} after the end of the {}-byte block at {start:#x} (allocated in {})",
                    if len == 1 { "" } else { "s" },
                    address - end,
                    if address - end == 1 { "" } else { "s" },
                    block.size,
                    describe(&block.site)
                ));
            }
        }
        // just before the next block
        if let Some((&next, block)) = state.live.range(address..).next() {
            if next - address <= NEAR && next != address {
                return Err(format!(
                    "{verb} of {len} byte{} at {address:#x} is {} byte{} before the {}-byte block at {next:#x} (allocated in {})",
                    if len == 1 { "" } else { "s" },
                    next - address,
                    if next - address == 1 { "" } else { "s" },
                    block.size,
                    describe(&block.site)
                ));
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
                self.epoch.fetch_add(1, Ordering::Relaxed);
                block.init = None;
            }
        }
    }

    /// `len` bytes at `address` were written by something that is not a load or a store of the program (`memcpy`).
    pub fn mark_init(&self, address: usize, len: usize) {
        let mut state = self.state.lock();
        if let Some(start) = state.containing(address) {
            if let Some(Block {
                init: Some(bits),
                size,
                ..
            }) = state.live.get_mut(&start)
            {
                let offset = address - start;
                bits.set(offset, len.min(*size - offset));
            }
        }
    }

    fn site(&self) -> Captured {
        self.site_of(MAX_FRAMES)
    }

    /// The place of an allocation or a free: the VM's stack when the interpreter set one, else the machine frames (at most `frames` of them).
    fn site_of(&self, frames: usize) -> Captured {
        if !self.tracking_sites() {
            return Captured::Unknown;
        }
        match SITE.with(|s| s.borrow_mut().take()) {
            Some(backtrace) => Captured::Vm(backtrace),
            None => Captured::Native(native_stack_of(frames)),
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
        Tracker::thread().map(|n| n.to_string())
    }

    /// A block of `size` bytes at `address` was made: its bytes are not written yet (what checking asks about).
    pub fn track(&self, address: usize, size: usize) {
        self.track_init(address, size, false);
    }

    /// As [`Tracker::track`], for a block that starts written (`calloc`).
    pub fn track_zeroed(&self, address: usize, size: usize) {
        self.track_init(address, size, true);
    }

    fn track_init(&self, address: usize, size: usize, zeroed: bool) {
        let site = self.site();
        self.count_alloc(size);
        // (a block of up to 128 bytes keeps its bits in the entry itself)
        let init = self.checking().then(|| Init::new(size, zeroed));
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
        let site = state.sites.intern(site);
        state.live.insert(
            address,
            Block {
                size,
                site,
                thread: Tracker::thread(),
                init,
                seq: self.allocations.load(Ordering::Relaxed),
                stopped: None,
            },
        );
    }

    /// The block at `address` is being freed: `Ok(its size)` and it is no longer live (the caller frees it), or the kind of bad free it would be
    /// (nothing is recorded: the caller may know better, e.g. that the block is a C library's, and otherwise calls [`Tracker::record_bad`]).
    pub fn untrack(&self, address: usize) -> Result<usize, BadKind> {
        let mut state = self.state.lock();
        self.epoch.fetch_add(1, Ordering::Relaxed);
        match state.live.remove(&address) {
            Some(block) => {
                let size = block.size;
                // where it was freed, for the message of a use after free (only when checking: the capture costs)
                let freed_at = if self.checking() {
                    state.sites.intern(self.site_of(6))
                } else {
                    Site::Unknown
                };
                state.remember_freed(address, block, freed_at);
                drop(state);
                self.count_free(size);
                Ok(size)
            }
            None => Err(if state.freed.contains_key(&address) {
                BadKind::DoubleFree
            } else if state.containing(address).is_some() {
                BadKind::InteriorFree
            } else {
                BadKind::UnknownFree
            }),
        }
    }

    /// The `limit` biggest live blocks, biggest first, with the places that made them in a few words (for a screen that shows them: it does not clone
    /// every site of a heap with a million blocks).
    pub fn largest(&self, limit: usize) -> Vec<LiveBlock> {
        let state = self.state.lock();
        let mut sizes: Vec<(usize, usize)> = state.live.iter().map(|(a, b)| (b.size, *a)).collect();
        // the `limit` biggest, ties by address
        let cut = limit.min(sizes.len());
        if cut < sizes.len() {
            sizes.select_nth_unstable_by(cut, |a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            sizes.truncate(cut);
        }
        sizes.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        sizes
            .into_iter()
            .filter_map(|(size, address)| {
                let block = state.live.get(&address)?;
                Some(LiveBlock {
                    address,
                    size,
                    site: describe_site(&block.site),
                    thread: block.thread.as_ref().map(|t| t.to_string()),
                })
            })
            .collect()
    }

    /// What is wrong with an access at `address` of `len` bytes that the code has shown to be outside the live block that starts at `block`.
    pub fn bounds_message(&self, block: usize, address: usize, len: usize, write: bool) -> String {
        let verb = if write { "write" } else { "read" };
        let plural = |n: usize| if n == 1 { "" } else { "s" };
        let state = self.state.lock();
        let Some(b) = state.live.get(&block) else {
            return format!(
                "{verb} of {len} byte{} at {address:#x} is outside the block at {block:#x}, which is not live",
                plural(len)
            );
        };
        let end = block + b.size;
        let site = describe_site(&b.site);
        if address < block {
            let by = block - address;
            format!(
                "{verb} of {len} byte{} at {address:#x} is {by} byte{} before the {}-byte block at {block:#x} (allocated in {site})",
                plural(len),
                plural(by),
                b.size
            )
        } else if address >= end {
            let by = address - end;
            format!(
                "{verb} of {len} byte{} at {address:#x} is {by} byte{} after the end of the {}-byte block at {block:#x} (allocated in {site})",
                plural(len),
                plural(by),
                b.size
            )
        } else {
            let by = address + len - end;
            format!(
                "{verb} of {len} byte{} at {address:#x} goes {by} byte{} past the end of the {}-byte block at {block:#x} (allocated in {site})",
                plural(len),
                plural(by),
                b.size
            )
        }
    }

    /// The size of the live block that starts at `address`.
    pub fn size_of(&self, address: usize) -> Option<usize> {
        self.state.lock().live.get(&address).map(|b| b.size)
    }

    /// A block was resized, and now is `size` bytes at `new` (`old` when it did not move): the bytes written stay written, the new ones are not. `Ok`
    /// with the old size, or `Err` when no block was live at `old`.
    pub fn retrack(&self, old: usize, new: usize, size: usize) -> Result<usize, BadKind> {
        let mut state = self.state.lock();
        let Some(mut block) = state.live.remove(&old) else {
            return Err(BadKind::UnknownRealloc);
        };
        let before = block.size;
        // (the block changes under the questions native code remembers the answer to)
        self.epoch.fetch_add(1, Ordering::Relaxed);
        if let Some(bits) = &block.init {
            block.init = Some(bits.resized(size));
        }
        block.size = size;
        if new != old {
            let freed_at = if self.checking() {
                state.sites.intern(self.site())
            } else {
                Site::Unknown
            };
            let gone = Block {
                size: before,
                site: block.site.clone(),
                thread: block.thread.clone(),
                init: None,
                seq: block.seq,
                stopped: None,
            };
            state.remember_freed(old, gone, freed_at);
        }
        state.freed.remove(&new);
        state.live.insert(new, block);
        drop(state);
        self.count_resize(before, size);
        Ok(before)
    }

    /// The live block at `address` is not the record's any more (it was handed to the host): not a leak, not a free either. Its size.
    pub fn forget(&self, address: usize) -> Result<usize, String> {
        self.epoch.fetch_add(1, Ordering::Relaxed);
        let block = self.state.lock().live.remove(&address).ok_or_else(|| {
            format!("{address:#x} is not the start of a block of the VM's heap that is still live")
        })?;
        self.live_blocks.fetch_sub(1, Ordering::Relaxed);
        self.live_bytes.fetch_sub(block.size, Ordering::Relaxed);
        Ok(block.size)
    }

    /// A free that makes no sense: recorded in the report, with where it came from.
    pub fn record_bad(&self, kind: BadKind, address: usize) {
        let site = self.site();
        let mut state = self.state.lock();
        let site = state.sites.intern(site);
        state.bad.push(BadFree {
            kind,
            address,
            site,
            thread: Tracker::thread_name(),
        });
    }

    /// A free of a block a C library made, passed on to it (counted, not recorded).
    pub fn count_foreign(&self) {
        self.foreign_frees.fetch_add(1, Ordering::Relaxed);
    }

    /// The counters alone, for an allocator that does not keep the blocks (they are kept by [`Tracker::track`] and `untrack`, which call these).
    /// How many allocations there have been (the mark a call takes before it runs).
    pub fn allocation_count(&self) -> u64 {
        self.allocations.load(Ordering::Relaxed)
    }

    /// The call that began after `since` allocations stopped (with a panic, an error): the blocks made since that are still live are leaked by the stop, which
    /// the report says apart from the program's own leaks.
    pub fn mark_stopped(&self, since: u64, reason: &str) {
        let reason: Arc<str> = Arc::from(reason);
        let mut state = self.state.lock();
        for block in state.live.values_mut() {
            if block.seq > since && block.stopped.is_none() {
                block.stopped = Some(reason.clone());
            }
        }
    }

    /// Removes and returns the addresses of every live block allocated after `since` (used by test runners and
    /// isolated VM calls to free heap memory left behind by a panicked/aborted call without stack unwinding).
    pub fn take_since(&self, since: u64) -> Vec<usize> {
        let mut state = self.state.lock();
        let addrs: Vec<usize> = state
            .live
            .iter()
            .filter_map(|(&addr, b)| (b.seq > since).then_some(addr))
            .collect();
        let mut freed_bytes = 0usize;
        for &addr in &addrs {
            if let Some(block) = state.live.remove(&addr) {
                freed_bytes += block.size;
                state.remember_freed(addr, block, Site::Unknown);
            }
        }
        if !addrs.is_empty() {
            self.frees.fetch_add(addrs.len() as u64, Ordering::Relaxed);
            self.live_blocks.fetch_sub(addrs.len(), Ordering::Relaxed);
            self.live_bytes.fetch_sub(freed_bytes, Ordering::Relaxed);
        }
        addrs
    }

    pub fn count_alloc(&self, size: usize) {
        self.allocations.fetch_add(1, Ordering::Relaxed);
        self.live_blocks.fetch_add(1, Ordering::Relaxed);
        let live = self.live_bytes.fetch_add(size, Ordering::Relaxed) + size;
        self.peak_bytes.fetch_max(live, Ordering::Relaxed);
    }

    pub fn count_free(&self, size: usize) {
        self.frees.fetch_add(1, Ordering::Relaxed);
        self.live_blocks.fetch_sub(1, Ordering::Relaxed);
        self.live_bytes.fetch_sub(size, Ordering::Relaxed);
    }

    /// A block counted by `count_alloc` went to the host: no longer live, but not a free.
    pub fn count_handover(&self, size: usize) {
        self.live_blocks.fetch_sub(1, Ordering::Relaxed);
        self.live_bytes.fetch_sub(size, Ordering::Relaxed);
    }

    pub fn count_resize(&self, old: usize, new: usize) {
        let live = self.live_bytes.fetch_add(new, Ordering::Relaxed) + new;
        self.live_bytes.fetch_sub(old, Ordering::Relaxed);
        self.peak_bytes
            .fetch_max(live.saturating_sub(old), Ordering::Relaxed);
    }

    pub fn stats(&self) -> Stats {
        Stats {
            allocations: self.allocations.load(Ordering::Relaxed),
            frees: self.frees.load(Ordering::Relaxed),
            live_blocks: self.live_blocks.load(Ordering::Relaxed),
            live_bytes: self.live_bytes.load(Ordering::Relaxed),
            peak_bytes: self.peak_bytes.load(Ordering::Relaxed),
            foreign_frees: self.foreign_frees.load(Ordering::Relaxed),
        }
    }

    /// What is wrong now: the blocks still live, and the bad frees so far. When blocks are only counted (no [`Tracker::track`]), `counted` has them.
    pub fn report(&self) -> Report {
        let state = self.state.lock();
        let mut leaks: Vec<Leak> = state
            .live
            .iter()
            .map(|(a, b)| Leak {
                address: *a,
                size: b.size,
                site: b.site.clone(),
                thread: b.thread.as_ref().map(|n| n.to_string()),
                stopped: b.stopped.as_ref().map(|r| r.to_string()),
            })
            .collect();
        leaks.sort_by(|a, b| b.size.cmp(&a.size).then(a.address.cmp(&b.address)));
        let bad = state
            .bad
            .iter()
            .map(|b| BadFree {
                kind: b.kind,
                address: b.address,
                site: b.site.clone(),
                thread: b.thread.clone(),
            })
            .collect();
        drop(state);
        let stats = self.stats();
        let counted = (leaks.is_empty() && stats.live_blocks > 0)
            .then_some((stats.live_blocks, stats.live_bytes));
        Report {
            leaks,
            bad,
            stats,
            counted,
        }
    }
}

pub struct Leak {
    pub address: usize,
    pub size: usize,
    pub site: Site,
    pub thread: Option<String>,
    /// Why the call that made it stopped, when it did: the block is not the program's leak but the stop's (nothing is unwound, so nothing was freed).
    pub stopped: Option<String>,
}

/// What the heap found: leaks, bad frees, and the counters.
pub struct Report {
    pub leaks: Vec<Leak>,
    pub bad: Vec<BadFree>,
    pub stats: Stats,
    /// With `Accounting::Counters`: the blocks and bytes not freed, which is all that is known of them (`leaks` is empty).
    pub counted: Option<(usize, usize)>,
}

impl Report {
    /// Nothing to say.
    pub fn is_clean(&self) -> bool {
        self.leaks.iter().all(|l| l.stopped.is_some()) && self.bad.is_empty() && self.counted.is_none()
    }

    /// The blocks and bytes that a call that stopped (a panic) left behind: they are not the program's leaks, and are not in the groups of the report.
    pub fn stopped(&self) -> (usize, usize) {
        let blocks = self.leaks.iter().filter(|l| l.stopped.is_some());
        (blocks.clone().count(), blocks.map(|l| l.size).sum())
    }

    pub fn leaked_bytes(&self) -> usize {
        self.counted.map_or(0, |c| c.1) + self.leaks.iter().map(|l| l.size).sum::<usize>()
    }

    /// The report as text: a line of totals, then each place that leaked (the blocks allocated at the same place together) and each bad free, with
    /// the stack, the source line and the values at the place.
    pub fn render(&self) -> String {
        let mut out = String::new();
        // what a call that stopped left is said once, below: the groups are the program's own leaks
        let normal: Vec<&Leak> = self.leaks.iter().filter(|l| l.stopped.is_none()).collect();
        let leaked = self.counted.map_or(0, |c| c.1) + normal.iter().map(|l| l.size).sum::<usize>();
        let blocks = self.counted.map_or(normal.len(), |c| c.0);
        out.push_str(&format!(
            "memory: {} block{} ({} byte{}) never freed, {} bad free{} — {} allocation{}, {} free{}, peak {} bytes\n",
            blocks,
            if blocks == 1 { "" } else { "s" },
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
        let mut native: Vec<(Arc<[usize]>, usize, usize, &Leak)> = Vec::new();
        let mut unknown = (0usize, 0usize);
        for leak in normal.iter().copied() {
            match &leak.site {
                Site::Vm(bt) => {
                    if let Some(g) = groups.iter_mut().find(|g| matches!(&g.3.site, Site::Vm(b) if Arc::ptr_eq(b, bt))) {
                        g.1 += 1;
                        g.2 += leak.size;
                        continue;
                    }
                    let key: Vec<(String, OpId)> = bt
                        .frames
                        .iter()
                        .map(|f| (f.function.clone(), f.op))
                        .collect();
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
        let plural = |n: usize, one: &str, many: &str| {
            if n == 1 {
                one.to_owned()
            } else {
                many.to_owned()
            }
        };
        // the threads that allocated at one place, when it is more than one
        let threads_of = |same: &dyn Fn(&Leak) -> bool| -> String {
            let mut names: Vec<String> = normal
                .iter()
                .copied()
                .filter(|l| same(l))
                .map(|l| l.thread.clone().unwrap_or_else(|| "?".into()))
                .collect();
            names.sort();
            names.dedup();
            if names.len() < 2 {
                return String::new();
            }
            let shown: Vec<&str> = names.iter().take(4).map(String::as_str).collect();
            format!(
                " (threads: {}{})",
                shown.join(", "),
                if names.len() > 4 { ", …" } else { "" }
            )
        };
        for (key, count, bytes, leak) in &groups {
            let Site::Vm(bt) = &leak.site else { continue };
            let same = |l: &Leak| matches!(&l.site, Site::Vm(b) if b.frames.iter().map(|f| (f.function.clone(), f.op)).eq(key.iter().cloned()));
            let message = format!(
                "{count} block{} ({bytes} byte{}) allocated here and never freed{}",
                plural(*count, "", "s"),
                plural(*bytes, "", "s"),
                threads_of(&same)
            );
            out.push_str(&render_trace(
                bt.to_stack_trace(&message),
                leak.thread.as_deref(),
            ));
        }
        for (addrs, count, bytes, leak) in &native {
            let same = |l: &Leak| matches!(&l.site, Site::Native(a) if a == addrs);
            let message = format!(
                "{count} block{} ({bytes} byte{}) allocated by native code and never freed{}",
                plural(*count, "", "s"),
                plural(*bytes, "", "s"),
                threads_of(&same)
            );
            out.push_str(&render_trace(
                native_trace(&message, addrs),
                leak.thread.as_deref(),
            ));
        }
        if unknown.0 > 0 {
            out.push_str(&format!("{} block{} ({} bytes) never freed, allocated at an unknown place (site tracking is off)\n", unknown.0, plural(unknown.0, "", "s"), unknown.1));
        }
        let (stopped_blocks, stopped_bytes) = self.stopped();
        if stopped_blocks > 0 {
            let mut reasons: Vec<&str> = self.leaks.iter().filter_map(|l| l.stopped.as_deref()).collect();
            reasons.sort();
            reasons.dedup();
            out.push_str(&format!(
                "{stopped_blocks} block{} ({stopped_bytes} byte{}) left allocated because a call stopped (nothing is unwound): {}\n",
                plural(stopped_blocks, "", "s"),
                plural(stopped_bytes, "", "s"),
                reasons.iter().take(3).copied().collect::<Vec<_>>().join("; ")
            ));
        }
        for bad in &self.bad {
            let what = match bad.kind {
                BadKind::DoubleFree => format!(
                    "free of {:#x}, which was already freed (ignored)",
                    bad.address
                ),
                BadKind::InteriorFree => format!(
                    "free of {:#x}, which is inside a block and not its start (ignored)",
                    bad.address
                ),
                BadKind::UnknownFree => format!(
                    "free of {:#x}, which no allocator of this process knows (ignored)",
                    bad.address
                ),
                BadKind::UnknownRealloc => format!(
                    "realloc of {:#x}, which is not a live block of this heap (ignored)",
                    bad.address
                ),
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
        if !started
            && (name.contains("ffi_closure")
                || name.contains("heap_entry")
                || name.contains("4heap")
                || name.contains("dark_lang_dil2vm4heap"))
        {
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
    let mut text = thread_to_string(
        &Thread::new(info, trace),
        &StackTraceOptions::default(),
        &RendererConfig::default(),
    );
    if !text.ends_with('\n') {
        text.push('\n');
    }
    text.push('\n');
    text
}

/// What a thread remembers of the last blocks native code asked about (see [`Tracker::cache_hit`]).
struct Remembered {
    tracker: u64,
    epoch: u64,
    start: usize,
    end: usize,
    /// The bytes written, shared with the block's entry; `None` when the block is not tracked for them.
    bits: Option<Arc<[AtomicU64]>>,
}

thread_local! {
    static CACHE: std::cell::RefCell<[Option<Remembered>; 2]> = const { std::cell::RefCell::new([None, None]) };
    static NEXT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn remember(tracker: u64, epoch: u64, start: usize, end: usize, bits: Option<Arc<[AtomicU64]>>) {
    CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        // the entry of the same block is renewed; else the older of the two goes
        let at = cache
            .iter()
            .position(|e| {
                e.as_ref()
                    .is_some_and(|e| e.tracker == tracker && e.start == start)
            })
            .unwrap_or_else(|| NEXT.with(|n| n.replace(n.get() ^ 1)));
        cache[at] = Some(Remembered {
            tracker,
            epoch,
            start,
            end,
            bits,
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn native(site: &Site) -> &Arc<[usize]> {
        let Site::Native(stack) = site else { panic!("a native stack") };
        stack
    }

    #[test]
    fn a_stack_is_kept_once_and_dropped_when_nothing_refers_to_it() {
        let mut sites = Sites::default();
        let held = sites.intern(Captured::Native(vec![1, 2]));
        let again = sites.intern(Captured::Native(vec![1, 2]));
        let other = sites.intern(Captured::Native(vec![1, 3]));
        assert!(Arc::ptr_eq(native(&held), native(&again)));
        assert!(!Arc::ptr_eq(native(&held), native(&other)));
        drop((again, other));
        for i in 0..10 * SWEEP_AT {
            sites.intern(Captured::Native(vec![2, i]));
        }
        assert!(sites.native.len() <= SWEEP_AT, "{} stacks are kept", sites.native.len());
        assert!(Arc::ptr_eq(native(&held), native(&sites.intern(Captured::Native(vec![1, 2])))));
    }
}
