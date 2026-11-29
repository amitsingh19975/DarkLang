//! A bump allocator that many threads allocate from at once, with checkpoints.
//!
//! Allocation is lock-free: the arena is a list of chunks, each with an atomic cursor, and an
//! allocation is one compare-and-swap that moves the cursor of the newest chunk past the
//! allocation. Adding a chunk is lock-free too: a thread that runs out of room builds a chunk and
//! tries to install it with a compare-and-swap on the newest-chunk pointer; the loser of a race
//! gives its chunk back to the pool and uses the winner's. Threads that allocate a lot never wait
//! on each other, and nothing is freed one value at a time. The cursor, which every allocating
//! thread writes, sits on its own cache line, apart from the fields they only read.
//!
//! The design follows `BumpArena` in datasc (`datasc/core/allocator.hpp`).
//!
//! Values are never dropped: the arena hands out memory, so it is for plain data (strings,
//! numbers, slices of `Copy` types). What you allocate lives until the arena is reset or dropped.
//!
//! # Giving memory back
//!
//! Two ways, for two situations.
//!
//! **Scratch arenas** ([`SyncBump::scratch`]): a sibling arena for a unit of work. Everything
//! allocated from it is freed when it drops, while the arena it came from, and everything
//! allocated from that, is untouched, so any number of threads can each have their own at the
//! same time. Memory goes back to a pool the siblings share, so the next scratch arena reuses it
//! instead of asking the system.
//!
//! ```
//! use dark_lang_adt::sync_bump::SyncBump;
//!
//! let arena = SyncBump::new();
//! let name = arena.alloc_str("kept");
//! {
//!     let scratch = arena.scratch();
//!     assert_eq!(scratch.alloc_str("temporary"), "temporary");
//! } // the scratch memory is back in the pool
//! assert_eq!(name, "kept");
//! ```
//!
//! **Checkpoints** ([`SyncBump::checkpoint`], [`SyncBump::reset_to`]): roll one arena back in
//! place. That takes `&mut self`: every allocation is borrowed from `&self`, so the borrow
//! checker proves none of them is in use any more (nothing allocated before the checkpoint can
//! be kept, either) and no thread is allocating at the time. It suits a phase that allocates
//! freely and then throws it all away; [`SyncBump::scope`] is the same around a closure.
//!
//! ```
//! use dark_lang_adt::sync_bump::SyncBump;
//!
//! let mut arena = SyncBump::new();
//! let before = arena.checkpoint();
//! assert_eq!(arena.alloc_str("temporary"), "temporary");
//! arena.reset_to(before);
//! assert_eq!(arena.allocated_bytes(), 0);
//! ```

use std::{
    alloc::{Layout, handle_alloc_error},
    ptr::{self, NonNull},
    sync::{
        Mutex,
        atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering},
    },
};

use crate::string::Allocator;

/// Chunks start at this size and double up to [`MAX_CHUNK`].
const FIRST_CHUNK: usize = 64 * 1024;
const MAX_CHUNK: usize = 8 * 1024 * 1024;

/// Chunk data is aligned to a cache line (so is the header).
const HEADER_ALIGN: usize = 64;

/// The cursor alone on a cache line: every allocating thread writes it, and nothing read-mostly
/// may share the line or each allocation would also invalidate readers of that.
#[repr(align(64))]
struct Hot(AtomicUsize);

/// Header of a chunk; its data follows it in the same allocation.
#[repr(C, align(64))]
struct Chunk {
    /// The chunk before this one (older, so no newer than it).
    prev: *mut Chunk,
    /// Bytes of data after the header.
    cap: usize,
    /// Bytes of data handed out so far (on the next cache line).
    cursor: Hot,
}

const HEADER: usize = std::mem::size_of::<Chunk>();

impl Chunk {
    fn layout(cap: usize) -> Layout {
        Layout::from_size_align(HEADER + cap, HEADER_ALIGN).expect("chunk size")
    }

    /// Allocates an empty chunk behind `prev`.
    fn new(cap: usize, prev: *mut Chunk) -> *mut Chunk {
        let layout = Self::layout(cap);
        // SAFETY: the layout has a non-zero size.
        let raw = unsafe { std::alloc::alloc(layout) } as *mut Chunk;
        if raw.is_null() {
            handle_alloc_error(layout);
        }
        // SAFETY: `raw` is a fresh allocation big enough for the header.
        unsafe {
            raw.write(Chunk {
                prev,
                cap,
                cursor: Hot(AtomicUsize::new(0)),
            });
        }
        raw
    }

    /// # Safety
    /// `this` is a live chunk.
    unsafe fn data(this: *mut Chunk) -> *mut u8 {
        unsafe { (this as *mut u8).add(HEADER) }
    }

    /// Frees `this` alone.
    ///
    /// # Safety
    /// `this` came from [`Chunk::new`] and nothing refers into it any more.
    unsafe fn free(this: *mut Chunk) {
        let cap = unsafe { (*this).cap };
        unsafe { std::alloc::dealloc(this as *mut u8, Self::layout(cap)) }
    }
}

/// Chunks that arenas gave back, shared by an arena and its scratch siblings.
struct Pool {
    /// Chunk addresses (as integers: raw pointers would make the pool `!Send`).
    free: Mutex<Vec<usize>>,
}

/// More than this many spare chunks are freed rather than kept.
const MAX_POOLED: usize = 64;

impl Pool {
    /// A spare chunk with room for `need` bytes, emptied and linked behind `prev`.
    fn take(&self, need: usize, prev: *mut Chunk) -> Option<*mut Chunk> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let at = free
            .iter()
            .position(|&c| unsafe { (*(c as *mut Chunk)).cap } >= need)?;
        let chunk = free.swap_remove(at) as *mut Chunk;
        // SAFETY: a pooled chunk is alive and nobody else refers to it.
        unsafe {
            (*chunk).prev = prev;
            *(*chunk).cursor.0.get_mut() = 0;
        }
        Some(chunk)
    }

    /// Takes `chunk` back (or frees it if the pool is full).
    ///
    /// # Safety
    /// Nothing refers into `chunk` any more.
    unsafe fn give(&self, chunk: *mut Chunk) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if free.len() < MAX_POOLED {
            free.push(chunk as usize);
        } else {
            unsafe { Chunk::free(chunk) };
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        for c in self
            .free
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
        {
            // SAFETY: pooled chunks are unreferenced and freed once.
            unsafe { Chunk::free(c as *mut Chunk) };
        }
    }
}

/// Where an arena had got to; see [`SyncBump::checkpoint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checkpoint {
    arena: u64,
    chunk: usize,
    cursor: usize,
}

/// A thread-safe bump allocator. See the [module docs](self).
pub struct SyncBump {
    /// The newest chunk, which allocations come from; null before the first allocation.
    head: AtomicPtr<Chunk>,
    /// Data size of the next chunk to add.
    next_chunk: AtomicUsize,
    /// Spare chunks, shared with the scratch arenas made from this one.
    pool: std::sync::Arc<Pool>,
    /// Data size of this arena's first chunk (scratch siblings start the same way).
    first: usize,
    /// Tells this arena's checkpoints from another's.
    id: u64,
}

// SAFETY: the arena owns its chunks, which are reached through atomics; handing out disjoint
// ranges of them is what the cursor CAS guarantees. The raw pointers are never exposed.
unsafe impl Send for SyncBump {}
unsafe impl Sync for SyncBump {}

impl Default for SyncBump {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for SyncBump {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SyncBump")
            .field("allocated", &self.allocated_bytes())
            .field("capacity", &self.capacity())
            .finish()
    }
}

impl SyncBump {
    /// An empty arena. Nothing is allocated until the first allocation.
    pub fn new() -> Self {
        Self::with_first_chunk(FIRST_CHUNK)
    }

    /// An empty arena whose first chunk holds `bytes` (later chunks double from there), for an
    /// arena that is expected to stay small.
    pub fn with_first_chunk(bytes: usize) -> Self {
        static IDS: AtomicU64 = AtomicU64::new(0);
        Self {
            head: AtomicPtr::new(ptr::null_mut()),
            next_chunk: AtomicUsize::new(bytes.max(64)),
            pool: std::sync::Arc::new(Pool {
                free: Mutex::new(Vec::new()),
            }),
            first: bytes.max(64),
            id: IDS.fetch_add(1, Ordering::Relaxed),
        }
    }

    // MARK: Allocating

    /// Memory for `layout`, valid until the arena is reset or dropped.
    pub fn alloc_layout(&self, layout: Layout) -> NonNull<u8> {
        if layout.size() == 0 {
            // SAFETY: an alignment is never zero.
            return unsafe { NonNull::new_unchecked(layout.align() as *mut u8) };
        }
        loop {
            let head = self.head.load(Ordering::Acquire);
            if let Some(p) = Self::bump(head, layout) {
                return p;
            }
            self.grow(head, layout);
        }
    }

    /// Moves `chunk`'s cursor past `layout`, if it fits.
    fn bump(chunk: *mut Chunk, layout: Layout) -> Option<NonNull<u8>> {
        if chunk.is_null() {
            return None;
        }
        // SAFETY: a chunk in the list stays alive until the arena is reset (which needs `&mut`).
        let (cap, cursor, base) = unsafe { ((*chunk).cap, &(*chunk).cursor.0, Chunk::data(chunk)) };
        let mut cur = cursor.load(Ordering::Relaxed);
        loop {
            let start =
                (base as usize + cur).checked_next_multiple_of(layout.align())? - base as usize;
            let end = start.checked_add(layout.size())?;
            if end > cap {
                return None;
            }
            // Relaxed is enough: the CAS is what makes the range this caller's alone; whoever
            // shares the pointer with another thread orders the data itself.
            match cursor.compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed) {
                // SAFETY: `start..end` is inside the chunk, past anything handed out before.
                Ok(_) => return Some(unsafe { NonNull::new_unchecked(base.add(start)) }),
                Err(seen) => cur = seen,
            }
        }
    }

    /// Adds a chunk that has room for `layout` after `seen`, unless another thread beat us to
    /// it (then its chunk is used and ours goes back to the pool).
    #[cold]
    fn grow(&self, seen: *mut Chunk, layout: Layout) {
        let want = layout.size().saturating_add(layout.align());
        let size = self.next_chunk.load(Ordering::Relaxed).max(want);
        let chunk = match self.pool.take(want, seen) {
            Some(spare) => spare,
            None => Chunk::new(size, seen),
        };
        match self
            .head
            .compare_exchange(seen, chunk, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                let cap = unsafe { (*chunk).cap };
                self.next_chunk
                    .store(cap.saturating_mul(2).min(MAX_CHUNK), Ordering::Relaxed);
            }
            // SAFETY: the chunk was never published, so nothing refers into it.
            Err(_) => unsafe { self.pool.give(chunk) },
        }
    }

    /// Moves `value` into the arena. It is never dropped.
    // `&mut` from `&self` is sound here, as in any bump arena: every allocation is fresh memory no other reference
    // reaches, and the memory is only reused through `reset` / `reset_to`, which take `&mut self`.
    #[allow(clippy::mut_from_ref)]
    pub fn alloc<T>(&self, value: T) -> &mut T {
        let p = self.alloc_layout(Layout::new::<T>()).cast::<T>();
        // SAFETY: fresh, aligned, exclusively ours, and alive as long as `&self`.
        unsafe {
            p.as_ptr().write(value);
            &mut *p.as_ptr()
        }
    }

    /// A copy of `src` in the arena.
    #[allow(clippy::mut_from_ref)] // as in `alloc`
    pub fn alloc_slice_copy<T: Copy>(&self, src: &[T]) -> &mut [T] {
        let layout = Layout::for_value(src);
        let p = self.alloc_layout(layout).cast::<T>();
        // SAFETY: as in `alloc`; `src` cannot overlap fresh memory.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), p.as_ptr(), src.len());
            std::slice::from_raw_parts_mut(p.as_ptr(), src.len())
        }
    }

    /// A copy of `s` in the arena.
    pub fn alloc_str(&self, s: &str) -> &str {
        let bytes = self.alloc_slice_copy(s.as_bytes());
        // SAFETY: a byte-for-byte copy of valid UTF-8.
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }

    // MARK: Checkpoints

    /// How far the arena has filled. Allocations made after this are given back by
    /// [`reset_to`](Self::reset_to).
    pub fn checkpoint(&self) -> Checkpoint {
        let head = self.head.load(Ordering::Acquire);
        let cursor = if head.is_null() {
            0
        } else {
            // SAFETY: a chunk in the list is alive.
            unsafe { (*head).cursor.0.load(Ordering::Acquire) }
        };
        Checkpoint {
            arena: self.id,
            chunk: head as usize,
            cursor,
        }
    }

    /// Gives back everything allocated since `checkpoint`. Chunks added since are freed; the
    /// chunk it was taken in is reused from where it was.
    ///
    /// # Panics
    /// If `checkpoint` is from another arena, or from before a reset that went further back.
    pub fn reset_to(&mut self, checkpoint: Checkpoint) {
        assert_eq!(checkpoint.arena, self.id, "checkpoint from another arena");
        let target = checkpoint.chunk as *mut Chunk;

        // the chunk must still be in the list: walk to it before freeing anything
        let mut at = *self.head.get_mut();
        while at != target {
            assert!(!at.is_null(), "checkpoint is from before an earlier reset");
            // SAFETY: a chunk in the list is alive.
            at = unsafe { (*at).prev };
        }

        let mut head = *self.head.get_mut();
        while head != target {
            // SAFETY: `&mut self`: nothing borrowed from the arena is still in use.
            let prev = unsafe { (*head).prev };
            unsafe { self.pool.give(head) };
            head = prev;
        }
        *self.head.get_mut() = head;
        if !head.is_null() {
            // SAFETY: as above.
            unsafe { *(*head).cursor.0.get_mut() = checkpoint.cursor };
        }
    }

    /// A new arena for a unit of work: independent of this one (its allocations are freed when
    /// it drops, this one's are untouched), sharing this one's pool of spare chunks.
    pub fn scratch(&self) -> SyncBump {
        let mut sibling = SyncBump::with_first_chunk(self.first);
        sibling.pool = self.pool.clone();
        sibling.id = {
            // a scratch arena's checkpoints are its own
            static IDS: AtomicU64 = AtomicU64::new(1 << 62);
            IDS.fetch_add(1, Ordering::Relaxed)
        };
        sibling
    }

    /// Runs `f` and then gives back everything it allocated.
    pub fn scope<R>(&mut self, f: impl FnOnce(&SyncBump) -> R) -> R {
        let checkpoint = self.checkpoint();
        let out = f(self);
        self.reset_to(checkpoint);
        out
    }

    /// Gives back everything, keeping the newest (largest) chunk for reuse.
    pub fn reset(&mut self) {
        let head = *self.head.get_mut();
        if head.is_null() {
            return;
        }
        // SAFETY: `&mut self`: nothing borrowed from the arena is still in use.
        unsafe {
            let mut older = (*head).prev;
            (*head).prev = ptr::null_mut();
            *(*head).cursor.0.get_mut() = 0;
            while !older.is_null() {
                let prev = (*older).prev;
                self.pool.give(older);
                older = prev;
            }
        }
    }

    // MARK: Sizes

    /// Bytes handed out, padding included.
    pub fn allocated_bytes(&self) -> usize {
        self.chunks()
            .map(|c| unsafe { (*c).cursor.0.load(Ordering::Relaxed) })
            .sum()
    }

    /// Bytes the chunks hold in all.
    pub fn capacity(&self) -> usize {
        self.chunks().map(|c| unsafe { (*c).cap }).sum()
    }

    fn chunks(&self) -> impl Iterator<Item = *mut Chunk> {
        let mut at = self.head.load(Ordering::Acquire);
        std::iter::from_fn(move || {
            if at.is_null() {
                return None;
            }
            let this = at;
            // SAFETY: a chunk in the list is alive while `&self` is.
            at = unsafe { (*this).prev };
            Some(this)
        })
    }
}

impl Drop for SyncBump {
    fn drop(&mut self) {
        let mut at = *self.head.get_mut();
        while !at.is_null() {
            // SAFETY: `&mut self`; each chunk is given back once.
            let prev = unsafe { (*at).prev };
            unsafe { self.pool.give(at) };
            at = prev;
        }
    }
}

/// A [`SyncBump`] as the allocator of an [`AString`](crate::string::AString): growth happens in
/// place while the string is the newest allocation, and freeing is a no-op.
pub struct SyncBumpAlloc<'a>(&'a SyncBump);

impl<'a> SyncBumpAlloc<'a> {
    pub fn new(arena: &'a SyncBump) -> Self {
        Self(arena)
    }
}

unsafe impl Allocator for SyncBumpAlloc<'_> {
    fn allocate(&self, layout: Layout) -> *mut u8 {
        self.0.alloc_layout(layout).as_ptr()
    }

    unsafe fn deallocate(&self, _ptr: *mut u8, _layout: Layout) {}

    unsafe fn grow(&self, ptr: *mut u8, old: Layout, new: Layout) -> *mut u8 {
        if !ptr.is_null()
            && old.size() != 0
            && self.0.try_extend(ptr, old.size(), new.size(), new.align())
        {
            return ptr;
        }
        let fresh = self.allocate(new);
        if !fresh.is_null() && !ptr.is_null() {
            // SAFETY: both ranges are live and `fresh` is new, so they do not overlap.
            unsafe { ptr::copy_nonoverlapping(ptr, fresh, old.size()) };
        }
        fresh
    }
}

impl SyncBump {
    /// Gives back the tail of the allocation of `old_size` bytes at `ptr`, keeping `new_size`,
    /// if it is the last one in the newest chunk. Returns whether it did.
    pub(crate) fn try_shrink(&self, ptr: *mut u8, old_size: usize, new_size: usize) -> bool {
        let head = self.head.load(Ordering::Acquire);
        if head.is_null() {
            return false;
        }
        // SAFETY: a chunk in the list is alive.
        let (cursor, base) = unsafe { (&(*head).cursor.0, Chunk::data(head) as usize) };
        let start = ptr as usize;
        if start < base {
            return false;
        }
        let offset = start - base;
        cursor
            .compare_exchange(
                offset + old_size,
                offset + new_size,
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_ok()
    }

    /// Extends the allocation of `old_size` bytes at `ptr` to `new_size` in place, if it is the
    /// last one in the newest chunk and the chunk has the room. `ptr` must be aligned to `align`.
    pub(crate) fn try_extend(
        &self,
        ptr: *mut u8,
        old_size: usize,
        new_size: usize,
        align: usize,
    ) -> bool {
        let head = self.head.load(Ordering::Acquire);
        if head.is_null() || (ptr as usize) % align != 0 {
            return false;
        }
        // SAFETY: a chunk in the list is alive.
        let (cap, cursor, base) =
            unsafe { ((*head).cap, &(*head).cursor.0, Chunk::data(head) as usize) };
        let start = ptr as usize;
        if start < base {
            return false;
        }
        let (offset, end) = (start - base, start - base + old_size);
        let want = offset + new_size;
        if want > cap {
            return false;
        }
        // only the last allocation can grow: the cursor must still sit at its end
        cursor
            .compare_exchange(end, want, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    }
}

// MARK: Collections

/// A growable array in a [`SyncBump`], for plain data (`Copy`, so nothing needs dropping).
///
/// Like `Vec`, but its memory comes from the arena and is never returned one array at a time:
/// growing extends in place while the array is the newest allocation, and otherwise copies to a
/// bigger block and leaves the old one for the arena to reclaim. [`into_slice`](Self::into_slice)
/// ends the building and keeps the result for as long as the arena lives.
pub struct ArenaVec<'a, T: Copy> {
    arena: &'a SyncBump,
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
}

impl<'a, T: Copy> ArenaVec<'a, T> {
    pub fn new_in(arena: &'a SyncBump) -> Self {
        Self {
            arena,
            ptr: NonNull::dangling(),
            len: 0,
            cap: if std::mem::size_of::<T>() == 0 {
                usize::MAX
            } else {
                0
            },
        }
    }

    pub fn with_capacity_in(cap: usize, arena: &'a SyncBump) -> Self {
        let mut v = Self::new_in(arena);
        v.reserve(cap);
        v
    }

    pub fn from_slice_in(src: &[T], arena: &'a SyncBump) -> Self {
        let mut v = Self::with_capacity_in(src.len(), arena);
        v.extend_from_slice(src);
        v
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `len` elements at `ptr` were written.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as in `as_slice`, and `&mut self` is the only way in.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Room for at least `extra` more elements.
    pub fn reserve(&mut self, extra: usize) {
        let need = self.len.checked_add(extra).expect("capacity overflow");
        if need <= self.cap {
            return;
        }
        let new_cap = need.max(self.cap.saturating_mul(2)).max(4);
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        let grown = self.cap != 0
            && self.arena.try_extend(
                self.ptr.as_ptr() as *mut u8,
                self.cap * size,
                new_cap * size,
                align,
            );
        if !grown {
            let layout = Layout::array::<T>(new_cap).expect("capacity overflow");
            let fresh = self.arena.alloc_layout(layout).cast::<T>();
            // SAFETY: fresh memory cannot overlap the old block; `len` elements are live.
            unsafe { ptr::copy_nonoverlapping(self.ptr.as_ptr(), fresh.as_ptr(), self.len) };
            self.ptr = fresh;
        }
        self.cap = new_cap;
    }

    pub fn push(&mut self, value: T) {
        if self.len == self.cap {
            self.reserve(1);
        }
        // SAFETY: `len < cap`, inside the block.
        unsafe { self.ptr.as_ptr().add(self.len).write(value) };
        self.len += 1;
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: the element was written and is `Copy`.
        Some(unsafe { self.ptr.as_ptr().add(self.len).read() })
    }

    pub fn extend_from_slice(&mut self, src: &[T]) {
        self.reserve(src.len());
        // SAFETY: room was reserved; `src` cannot overlap arena memory this array owns.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(self.len), src.len())
        };
        self.len += src.len();
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Ends the building: the elements, alive as long as the arena. Capacity that was never used
    /// goes back to the arena if this was its newest allocation (otherwise it stays as slack).
    pub fn into_slice(self) -> &'a [T] {
        let size = std::mem::size_of::<T>();
        if self.cap > self.len && size != 0 {
            self.arena.try_shrink(
                self.ptr.as_ptr() as *mut u8,
                self.cap * size,
                self.len * size,
            );
        }
        // SAFETY: the block belongs to the arena for `'a`, which `self` does not outlive.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> std::ops::Deref for ArenaVec<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy> std::ops::DerefMut for ArenaVec<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy> Extend<T> for ArenaVec<'_, T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        let iter = iter.into_iter();
        self.reserve(iter.size_hint().0);
        for v in iter {
            self.push(v);
        }
    }
}

impl<T: Copy + std::fmt::Debug> std::fmt::Debug for ArenaVec<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

/// A growable string in a [`SyncBump`]; see [`ArenaVec`].
pub struct ArenaString<'a> {
    bytes: ArenaVec<'a, u8>,
}

impl<'a> ArenaString<'a> {
    pub fn new_in(arena: &'a SyncBump) -> Self {
        Self {
            bytes: ArenaVec::new_in(arena),
        }
    }

    pub fn with_capacity_in(cap: usize, arena: &'a SyncBump) -> Self {
        Self {
            bytes: ArenaVec::with_capacity_in(cap, arena),
        }
    }

    pub fn from_str_in(s: &str, arena: &'a SyncBump) -> Self {
        let mut out = Self::with_capacity_in(s.len(), arena);
        out.push_str(s);
        out
    }

    pub fn push_str(&mut self, s: &str) {
        self.bytes.extend_from_slice(s.as_bytes());
    }

    pub fn push(&mut self, c: char) {
        self.push_str(c.encode_utf8(&mut [0; 4]));
    }

    pub fn as_str(&self) -> &str {
        // SAFETY: only whole `str`s and `char`s are ever pushed.
        unsafe { std::str::from_utf8_unchecked(self.bytes.as_slice()) }
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn clear(&mut self) {
        self.bytes.clear();
    }

    /// Ends the building: the text, alive as long as the arena.
    pub fn into_str(self) -> &'a str {
        // SAFETY: as in `as_str`.
        unsafe { std::str::from_utf8_unchecked(self.bytes.into_slice()) }
    }
}

impl std::ops::Deref for ArenaString<'_> {
    type Target = str;

    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl std::fmt::Write for ArenaString<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.push_str(s);
        Ok(())
    }
}

impl std::fmt::Display for ArenaString<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::fmt::Debug for ArenaString<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_str().fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::string::AString;
    use std::fmt::Write;

    #[test]
    fn allocations_are_aligned_and_disjoint() {
        let a = SyncBump::new();
        let mut seen: Vec<(usize, usize)> = Vec::new();
        for (size, align) in [(1, 1), (3, 1), (8, 8), (5, 4), (24, 16), (1, 64), (100, 8)] {
            let p = a.alloc_layout(Layout::from_size_align(size, align).unwrap());
            let at = p.as_ptr() as usize;
            assert_eq!(at % align, 0);
            assert!(seen.iter().all(|&(s, n)| at + size <= s || s + n <= at));
            seen.push((at, size));
        }
    }

    #[test]
    fn zero_sized_allocations_take_no_room() {
        let a = SyncBump::new();
        let p = a.alloc_layout(Layout::from_size_align(0, 8).unwrap());
        assert_eq!(p.as_ptr() as usize % 8, 0);
        assert_eq!(a.allocated_bytes(), 0);
    }

    #[test]
    fn values_and_strings_keep_their_contents() {
        let a = SyncBump::new();
        let n = a.alloc(41u64);
        *n += 1;
        let s = a.alloc_str("héllo");
        let v = a.alloc_slice_copy(&[1u32, 2, 3]);
        assert_eq!((*n, s, &*v), (42, "héllo", &[1, 2, 3][..]));
    }

    #[test]
    fn it_grows_by_adding_chunks_and_keeps_old_allocations() {
        let a = SyncBump::with_first_chunk(128);
        let first = a.alloc_str("first");
        let mut last = "";
        for i in 0..200 {
            last = a.alloc_str(&format!("string number {i}"));
        }
        assert_eq!(first, "first");
        assert_eq!(last, "string number 199");
        assert!(a.capacity() > 128);
    }

    #[test]
    fn an_allocation_bigger_than_a_chunk_gets_a_chunk_of_its_own() {
        let a = SyncBump::with_first_chunk(64);
        let big = vec![7u8; 100_000];
        let copy = a.alloc_slice_copy(&big);
        assert!(copy.iter().all(|&b| b == 7));
        assert!(a.capacity() >= 100_000);
    }

    #[test]
    fn reset_to_gives_back_what_was_allocated_since() {
        let mut a = SyncBump::with_first_chunk(256);
        let cp = a.checkpoint();
        let used = a.allocated_bytes();
        for _ in 0..100 {
            a.alloc_str("scratch scratch scratch");
        }
        assert!(a.allocated_bytes() > used);
        a.reset_to(cp);
        assert_eq!(a.allocated_bytes(), used);
        // and the room is reused
        let again = a.alloc_str("again");
        assert_eq!(again, "again");
        assert_eq!(a.allocated_bytes(), used + 5);
    }

    #[test]
    fn a_checkpoint_of_an_empty_arena_frees_everything() {
        let mut a = SyncBump::with_first_chunk(64);
        let cp = a.checkpoint();
        for _ in 0..50 {
            a.alloc_str("0123456789");
        }
        a.reset_to(cp);
        assert_eq!(a.capacity(), 0);
        assert_eq!(a.alloc_str("x"), "x");
    }

    #[test]
    fn checkpoints_nest() {
        let mut a = SyncBump::with_first_chunk(64);
        let outer = a.checkpoint();
        a.alloc_str("outer");
        let inner = a.checkpoint();
        a.alloc_str("inner scratch that is long enough to need another chunk, and more");
        a.reset_to(inner);
        a.alloc_str("after inner");
        a.reset_to(outer);
        assert_eq!(a.allocated_bytes(), 0);
    }

    #[test]
    fn scope_gives_back_what_the_closure_allocated() {
        let mut a = SyncBump::new();
        let before = a.allocated_bytes();
        let len = a.scope(|arena| arena.alloc_str("temporary").len());
        assert_eq!(len, 9);
        assert_eq!(a.allocated_bytes(), before);
    }

    #[test]
    fn reset_keeps_one_chunk_for_reuse() {
        let mut a = SyncBump::with_first_chunk(64);
        for _ in 0..50 {
            a.alloc_str("0123456789");
        }
        a.reset();
        assert_eq!(a.allocated_bytes(), 0);
        assert!(a.capacity() > 0);
        a.alloc_str("again");
    }

    #[test]
    #[should_panic(expected = "another arena")]
    fn a_checkpoint_from_another_arena_is_refused() {
        let other = SyncBump::new();
        let cp = other.checkpoint();
        SyncBump::new().reset_to(cp);
    }

    #[test]
    #[should_panic(expected = "before an earlier reset")]
    fn a_checkpoint_from_before_a_reset_is_refused() {
        let mut a = SyncBump::with_first_chunk(64);
        a.alloc_str("x");
        let cp = a.checkpoint();
        for _ in 0..50 {
            a.alloc_str("0123456789");
        }
        a.reset(); // frees the chunk `cp` was taken in
        a.reset_to(cp);
    }

    #[test]
    fn threads_get_disjoint_memory() {
        const THREADS: usize = 8;
        const EACH: usize = 20_000;
        let arena = SyncBump::with_first_chunk(1024);
        let slots: Vec<Vec<&mut [u8]>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..THREADS)
                .map(|t| {
                    let arena = &arena;
                    scope.spawn(move || {
                        (0..EACH)
                            .map(|i| {
                                let len = 1 + (i % 24);
                                let s = arena.alloc_slice_copy(&vec![t as u8; len]);
                                s
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        // nobody overwrote anybody: every slot still holds its thread's byte
        for (t, mine) in slots.iter().enumerate() {
            for (i, s) in mine.iter().enumerate() {
                assert_eq!(s.len(), 1 + (i % 24));
                assert!(
                    s.iter().all(|&b| b == t as u8),
                    "thread {t} slot {i} was overwritten"
                );
            }
        }
        // and no two slots overlap
        let mut ranges: Vec<(usize, usize)> = slots
            .iter()
            .flatten()
            .map(|s| (s.as_ptr() as usize, s.len()))
            .collect();
        ranges.sort_unstable();
        assert!(ranges.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0));
    }

    #[test]
    fn racing_to_grow_adds_one_chunk_per_need() {
        let arena = SyncBump::with_first_chunk(256);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..2_000 {
                        arena.alloc_str("0123456789abcdef");
                    }
                });
            }
        });
        // 8 * 2000 * 16 bytes were handed out, none lost to a lost race
        assert!(arena.allocated_bytes() >= 8 * 2_000 * 16);
    }

    #[test]
    fn a_scratch_arena_frees_its_own_and_leaves_the_parent_alone() {
        let a = SyncBump::with_first_chunk(256);
        let kept = a.alloc_str("kept");
        let before = a.allocated_bytes();
        {
            let scratch = a.scratch();
            for _ in 0..100 {
                scratch.alloc_str("scratch scratch scratch");
            }
            assert_eq!(a.allocated_bytes(), before);
            assert!(scratch.allocated_bytes() > 2000);
        }
        assert_eq!(kept, "kept");
        assert_eq!(a.allocated_bytes(), before);
    }

    #[test]
    fn scratch_arenas_reuse_each_others_memory() {
        let a = SyncBump::with_first_chunk(256);
        let first = {
            let s = a.scratch();
            s.alloc_str("x").as_ptr() as usize
        };
        let second = {
            let s = a.scratch();
            s.alloc_str("y").as_ptr() as usize
        };
        assert_eq!(
            first, second,
            "the chunk went back to the pool and came out again"
        );
    }

    #[test]
    fn scratch_arenas_on_many_threads_do_not_disturb_each_other() {
        let a = SyncBump::with_first_chunk(512);
        std::thread::scope(|scope| {
            for t in 0..8u8 {
                let a = &a;
                scope.spawn(move || {
                    for round in 0..200 {
                        let s = a.scratch();
                        let mine: Vec<&mut [u8]> =
                            (0..50).map(|_| s.alloc_slice_copy(&[t; 40])).collect();
                        assert!(
                            mine.iter().all(|m| m.iter().all(|&b| b == t)),
                            "round {round}"
                        );
                    }
                });
            }
        });
        assert_eq!(a.allocated_bytes(), 0);
    }

    #[test]
    fn a_vec_pushes_grows_and_keeps_its_elements() {
        let a = SyncBump::with_first_chunk(64);
        let mut v = ArenaVec::new_in(&a);
        for i in 0..1000u32 {
            v.push(i);
        }
        assert_eq!(v.len(), 1000);
        assert!(v.iter().copied().eq(0..1000));
        assert_eq!(v.pop(), Some(999));
        v.truncate(10);
        v.extend([7, 8, 9]);
        assert_eq!(&v[8..], &[8, 9, 7, 8, 9]);
    }

    #[test]
    fn a_vec_grows_in_place_while_it_is_the_newest_allocation() {
        let a = SyncBump::new();
        let mut v = ArenaVec::with_capacity_in(4, &a);
        v.extend_from_slice(&[1u64, 2, 3]);
        let before = v.as_ptr();
        for i in 0..500 {
            v.push(i);
        }
        assert_eq!(v.as_ptr(), before);
        assert_eq!(v.len(), 503);
    }

    #[test]
    fn finishing_a_vec_returns_the_unused_capacity() {
        let a = SyncBump::new();
        let mut v = ArenaVec::with_capacity_in(1000, &a);
        v.extend_from_slice(&[1u32, 2, 3]);
        assert!(a.allocated_bytes() >= 4000);
        let slice = v.into_slice();
        assert_eq!(slice, &[1, 2, 3]);
        assert_eq!(a.allocated_bytes(), 12);
    }

    #[test]
    fn finishing_a_vec_that_is_not_last_leaves_it_alone() {
        let a = SyncBump::new();
        let mut v = ArenaVec::with_capacity_in(100, &a);
        v.push(7u8);
        a.alloc_str("after");
        let used = a.allocated_bytes();
        assert_eq!(v.into_slice(), &[7]);
        assert_eq!(a.allocated_bytes(), used);
    }

    #[test]
    fn finishing_a_string_returns_the_unused_capacity() {
        let a = SyncBump::new();
        let mut s = ArenaString::with_capacity_in(500, &a);
        s.push_str("arith.addi");
        assert_eq!(s.into_str(), "arith.addi");
        assert_eq!(a.allocated_bytes(), 10);
    }

    #[test]
    fn two_vecs_building_at_once_do_not_overwrite_each_other() {
        let a = SyncBump::with_first_chunk(64);
        let (mut x, mut y) = (ArenaVec::new_in(&a), ArenaVec::new_in(&a));
        for i in 0..300u16 {
            x.push(i);
            y.push(!i);
        }
        assert!(x.iter().copied().eq(0..300));
        assert!(y.iter().copied().eq((0..300u16).map(|i| !i)));
    }

    #[test]
    fn into_slice_outlives_the_builder() {
        let a = SyncBump::new();
        let slice = {
            let mut v = ArenaVec::new_in(&a);
            v.extend_from_slice(&[1u8, 2, 3]);
            v.into_slice()
        };
        assert_eq!(slice, &[1, 2, 3]);
    }

    #[test]
    fn zero_sized_elements_need_no_memory() {
        let a = SyncBump::new();
        let mut v = ArenaVec::new_in(&a);
        for _ in 0..100 {
            v.push(());
        }
        assert_eq!(v.len(), 100);
        assert_eq!(a.allocated_bytes(), 0);
    }

    #[test]
    fn a_string_builds_and_ends_as_a_str() {
        let a = SyncBump::with_first_chunk(64);
        let mut s = ArenaString::new_in(&a);
        s.push_str("arith");
        s.push('.');
        s.push_str("añadir");
        write!(s, "-{}", 42).unwrap();
        assert_eq!(s.as_str(), "arith.añadir-42");
        let kept: &str = s.into_str();
        assert_eq!(kept, "arith.añadir-42");
    }

    #[test]
    fn a_string_grows_in_place_while_it_is_the_last_allocation() {
        let a = SyncBump::new();
        let mut s = AString::with_capacity_in(4, SyncBumpAlloc::new(&a));
        s.push_str("ab");
        let before = s.as_str().as_ptr();
        for _ in 0..200 {
            s.push_str("0123456789");
        }
        assert_eq!(s.as_str().len(), 2002);
        assert_eq!(
            s.as_str().as_ptr(),
            before,
            "it moved although nothing else was allocated"
        );
    }

    #[test]
    fn a_string_that_is_not_last_moves_instead() {
        let a = SyncBump::new();
        let mut s = AString::with_capacity_in(4, SyncBumpAlloc::new(&a));
        s.push_str("ab");
        a.alloc_str("in the way");
        for _ in 0..50 {
            s.push_str("0123456789");
        }
        assert!(s.as_str().starts_with("ab0123"));
        assert_eq!(s.as_str().len(), 502);
    }
}
