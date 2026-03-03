use std::marker::PhantomData;

use memmap2::MmapMut;
use region::Protection;

const FALLBACK_STACK_SIZE: usize = 16 * 1024 * 1024; // 16 MiB

// Process-wide peak cursor across all threads, updated on every alloc_stack.
// Only meaningful in debug builds; release builds omit it entirely.
#[cfg(debug_assertions)]
static STACK_PEAK_USAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// =============================================================================
// MARK: StackRegion
// =============================================================================

pub(crate) struct StackRegion {
    /// Backing anonymous mmap. Kept alive for the lifetime of this struct.
    mapping: Option<MmapMut>,
    /// Raw pointer to the first usable byte (page-aligned).
    /// Derived from `mapping` and never outlives it.
    base: *mut u8,
    /// Number of usable bytes (total mapping minus the trailing guard page).
    size: usize,
    /// Byte offset of the next free slot; always <= `size`.
    pub(crate) cursor: usize,
    /// Cached OS page size (used for guard-page arithmetic).
    page_size: usize,

    /// SAFETY: `StackRegion` is exclusively accessed via `STACK_STATE`, which is
    /// `thread_local!`.
    _not_send_sync: PhantomData<*const ()>,
}

impl StackRegion {
    pub(crate) fn new() -> Self {
        Self::new_with_size(FALLBACK_STACK_SIZE)
    }

    pub(crate) fn new_with_size(size: usize) -> Self {
        let mut tmp = Self {
            mapping: None,
            base: std::ptr::null_mut(),
            size: if size == 0 { FALLBACK_STACK_SIZE } else { size },
            cursor: 0,
            page_size: 0,
            _not_send_sync: Default::default(),
        };
        tmp.init_with_guard();
        tmp
    }

    /// Base pointer of the usable region. Panics in debug builds if `init_with_guard`
    /// has not yet been called (should be caught by `ensure_init` callers).
    pub(crate) fn base_ptr(&self) -> *mut u8 {
        debug_assert!(self.mapping.is_some(), "StackRegion accessed before init");
        self.base
    }

    pub(crate) fn size(&self) -> usize {
        self.size
    }

    // =========================================================================
    // MARK: Initialisation
    // =========================================================================

    /// Map the stack region and install a guard page at the top (immediately
    /// above the last usable byte). The guard page is PROT_NONE so any overflow
    /// produces a hardware fault rather than silently corrupting memory.
    ///
    /// Layout (addresses increasing →):
    ///
    /// ```text
    /// [  usable region (stack_pages_size bytes)  ][ guard page ]
    /// ^base                                        ^base+size
    /// ```
    ///
    /// The VM bump pointer grows upward from `base`. Any allocation that
    /// exceeds `size` is caught first by the software bounds check in
    /// `alloc_stack`; the hardware guard page is the last-resort safety net.
    fn init_with_guard(&mut self) {
        let page_size = region::page::size();
        debug_assert!(
            page_size.is_power_of_two(),
            "page size must be a power of two"
        );

        let requested = self.size;

        // Round up to the nearest page boundary.
        let stack_pages_size = requested
            .checked_add(page_size - 1)
            .expect("stack size overflow during page alignment")
            & !(page_size - 1);

        // Reserve one extra page for the guard.
        let total_size = stack_pages_size
            .checked_add(page_size)
            .expect("stack size + guard page overflows usize");

        // Anonymous mapping: writable, not backed by any file.
        let mut mmap =
            MmapMut::map_anon(total_size).expect("Failed to create anonymous mapping for VM stack");

        // Protect the guard page (immediately above the usable region).
        // SAFETY: `guard_ptr` points one page past the usable region inside
        // the same `mmap` allocation; `page_size` is its exact size.
        unsafe {
            let guard_ptr = mmap.as_ptr().add(stack_pages_size);
            region::protect(guard_ptr, page_size, Protection::NONE)
                .expect("Failed to mark guard page as PROT_NONE");
        }

        self.base = mmap.as_mut_ptr();
        self.mapping = Some(mmap);
        self.size = stack_pages_size; // guard page is excluded
        self.page_size = page_size;
        self.cursor = 0;
    }

    // =========================================================================
    // MARK: Peak tracking (debug only)
    // =========================================================================

    /// Update the process-wide peak cursor.
    /// Called by `VMContext::alloc_stack` after advancing `cursor`.
    #[cfg(debug_assertions)]
    pub(crate) fn update_peak(&self) {
        STACK_PEAK_USAGE.fetch_max(self.cursor, std::sync::atomic::Ordering::Relaxed);
    }

    /// No-op shim in release builds.
    #[cfg(not(debug_assertions))]
    #[inline(always)]
    pub(crate) fn update_peak(&self) {}

    /// Read the high-water mark of `cursor` across all threads.
    /// Useful for diagnosing stack sizing at development time.
    #[cfg(debug_assertions)]
    pub(crate) fn peak_usage() -> usize {
        STACK_PEAK_USAGE.load(std::sync::atomic::Ordering::Relaxed)
    }
}
