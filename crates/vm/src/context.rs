use ahash::HashSet;
use crossbeam_epoch::{self as epoch, Atomic};
use std::sync::{Arc, RwLock, atomic::Ordering};

use crate::{ops::TrapCode, stack::StackRegion};

#[cfg(target_pointer_width = "64")]
const STACK_TAG: usize = 1 << 63;
#[cfg(target_pointer_width = "64")]
const EXTERNAL_TAG: usize = 1 << 62;
#[cfg(target_pointer_width = "64")]
const DOMAIN_MASK: usize = STACK_TAG | EXTERNAL_TAG;

#[cfg(target_pointer_width = "32")]
const STACK_TAG: usize = 1 << 31;
#[cfg(target_pointer_width = "32")]
const EXTERNAL_TAG: usize = 1 << 30;
#[cfg(target_pointer_width = "32")]
const DOMAIN_MASK: usize = STACK_TAG | EXTERNAL_TAG;

/// Written to `magic` in every live allocation header.
const HEAP_MAGIC: usize = 0xDEAD_BEEF;
/// Written to `magic` on free. Non-zero and distinct from `HEAP_MAGIC` so
/// that a zeroed-out header can never be mistaken for either a live or a freed
/// allocation, and a freed header cannot be mistaken for a live one.
const FREED_MAGIC: usize = 0xDEAD_D0AD;
/// Written in the four bytes immediately following the user region (debug only).
const FOOTER_CANARY: u32 = 0xFEED_FACE;

// =============================================================================
// MARK: VMPtr
// =============================================================================

#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct VMPtr(pub usize);

impl VMPtr {
    /// Null pointer in the heap domain.
    pub(crate) const NULL: Self = VMPtr(0);

    /// Null pointer in the external domain — distinct from heap null,
    /// useful when you need a typed "no external pointer" sentinel.
    pub(crate) const NULL_EXTERNAL: Self = VMPtr(EXTERNAL_TAG);

    #[inline]
    pub(crate) fn is_stack(self) -> bool {
        (self.0 & STACK_TAG) != 0
    }
    #[inline]
    pub(crate) fn is_external(self) -> bool {
        (self.0 & EXTERNAL_TAG) != 0
    }
    #[inline]
    pub(crate) fn is_heap(self) -> bool {
        (self.0 & DOMAIN_MASK) == 0
    }
    #[inline]
    pub(crate) fn is_null(self) -> bool {
        (self.0 & !DOMAIN_MASK) == 0
    }
    #[inline]
    pub(crate) fn untagged(self) -> usize {
        self.0 & !DOMAIN_MASK
    }

    pub(crate) fn resolve(self, ctx: &VMContext) -> *mut u8 {
        if self.is_stack() {
            let stack = ctx.stack.read().expect("lock should not fail");
            unsafe { stack.base_ptr().add(self.untagged()) }
        } else {
            // Both heap and external: the raw address is stored directly.
            self.untagged() as *mut u8
        }
    }

    pub(crate) fn add(self, offset: isize) -> Self {
        let addr = (self.untagged() as isize).wrapping_add(offset) as usize;
        VMPtr(addr | (self.0 & DOMAIN_MASK))
    }

    /// Wrap a raw host pointer as a heap VMPtr.
    /// The pointer must point into an allocation produced by `heap_alloc`
    /// (i.e. it must be preceded by a valid `DiagnosticHeader`).
    #[inline]
    pub(crate) fn heap(host_ptr: *mut u8) -> Self {
        debug_assert!(
            (host_ptr as usize & DOMAIN_MASK) == 0,
            "heap pointer uses domain tag bits"
        );
        VMPtr(host_ptr as usize)
    }

    /// Wrap a raw host pointer as an external VMPtr.
    /// Use for static memory, module data segment, FFI-returned pointers,
    /// and any allocation that has no `DiagnosticHeader`.
    /// The pointer must remain valid for the lifetime of any `VMPtr` derived from it.
    #[inline]
    pub(crate) fn external(host_ptr: *const u8) -> Self {
        debug_assert!(
            (host_ptr as usize & DOMAIN_MASK) == 0,
            "external pointer uses domain tag bits"
        );
        VMPtr((host_ptr as usize) | EXTERNAL_TAG)
    }

    /// Wrap a stack offset as a stack VMPtr.
    /// `offset` must be a byte offset from the stack base produced by `alloc_stack`.
    #[inline]
    pub(crate) fn stack(offset: usize) -> Self {
        debug_assert!(
            (offset & DOMAIN_MASK) == 0,
            "stack offset uses domain tag bits"
        );
        VMPtr(offset | STACK_TAG)
    }
}

// =============================================================================
// MARK: DiagnosticHeader
// =============================================================================

/// Stored immediately before every heap-allocated user region.
///
/// `magic`, `size`, and `align` are present in ALL build configurations so that
/// `heap_free` can reconstruct the exact `Layout` (and detect double-free /
/// wild-pointer frees) without #[cfg] gymnastics at every call site.
///
/// Memory layout:
/// ```text
/// [ DiagnosticHeader (16 B aligned) ][ ... size user bytes ... ][ footer: u32 (debug only) ]
/// ^raw_ptr                            ^VMPtr (returned to caller)
/// ```
#[repr(C, align(16))]
struct DiagnosticHeader {
    /// `HEAP_MAGIC` while live; `FREED_MAGIC` after the matching `heap_free`.
    magic: usize,
    /// Usable bytes requested by the caller (excludes header and footer).
    size: usize,
    /// Effective alignment stored at allocation time.
    ///
    /// Must be stored so that `heap_free` can reconstruct the **identical**
    /// `Layout` passed to the allocator, even in release builds where the
    /// header occupies fewer bytes than in debug.
    align: usize,

    /// Source-level bytecode PC of the allocating instruction.
    #[cfg(debug_assertions)]
    pc_owner: usize,
    /// Lock-free intrusive link for the process-wide leak-tracking list.
    /// Nodes are only ever inserted, never removed; `report_leaks` filters by
    /// `magic == HEAP_MAGIC` to skip freed entries without consulting the list
    /// size.
    #[cfg(debug_assertions)]
    next: Atomic<DiagnosticHeader>,
}

/// Process-wide linked list of every allocation ever made (debug only).
#[cfg(debug_assertions)]
static GLOBAL_ALLOC_LIST: Atomic<DiagnosticHeader> = Atomic::null();

// =============================================================================
// MARK: VMContext
// =============================================================================

pub(crate) struct VMContext {
    pub(crate) allocator: Arc<dyn VMAllocator>,
    pub(crate) stack: Arc<RwLock<StackRegion>>,
    #[cfg(debug_assertions)]
    heap_allocs: Arc<RwLock<HashSet<usize>>>,
}

impl VMContext {
    pub(crate) fn new(allocator: Arc<dyn VMAllocator>, stack_size: Option<usize>) -> Self {
        Self {
            allocator,
            stack: Arc::new(RwLock::new(StackRegion::new_with_size(
                stack_size.unwrap_or_default(),
            ))),
            #[cfg(debug_assertions)]
            heap_allocs: Default::default(),
        }
    }

    pub(crate) fn with_stack_size(stack_size: Option<usize>) -> Self {
        Self::new(Arc::new(GlobalVMAlloc), stack_size)
    }
}

impl Default for VMContext {
    fn default() -> Self {
        Self::new(Arc::new(GlobalVMAlloc), None)
    }
}

// =============================================================================
// MARK: Heap allocation
// =============================================================================

impl VMContext {
    pub fn heap_alloc(&self, size: usize, align: usize, pc: usize) -> Result<VMPtr, TrapCode> {
        let header_size = std::mem::size_of::<DiagnosticHeader>();
        let footer_size: usize = if cfg!(debug_assertions) {
            std::mem::size_of::<u32>()
        } else {
            0
        };

        let total_size = header_size
            .checked_add(size)
            .and_then(|s| s.checked_add(footer_size))
            .ok_or(TrapCode::SizeOverflow)?;

        // Alignment must satisfy both the caller's request and the header's own
        // alignment requirement so that header fields can be accessed safely.
        let final_align = align.max(std::mem::align_of::<DiagnosticHeader>());
        let layout = std::alloc::Layout::from_size_align(total_size, final_align)
            .map_err(|_| TrapCode::SizeOverflow)?;

        let raw = self.allocator.alloc(layout) as *mut DiagnosticHeader;
        if raw.is_null() {
            return Err(TrapCode::AllocFailed);
        }

        #[cfg(debug_assertions)]
        {
            self.heap_allocs
                .write()
                .expect("lock should not fail")
                .insert(raw as usize);
        }

        // SAFETY: `raw` is freshly allocated, non-null, and correctly aligned
        // for `DiagnosticHeader`. No aliases exist yet.
        unsafe {
            // Always write magic, size, and align; they are present in all builds.
            std::ptr::write(
                raw,
                DiagnosticHeader {
                    magic: HEAP_MAGIC,
                    size,
                    align: final_align,
                    #[cfg(debug_assertions)]
                    pc_owner: pc,
                    #[cfg(debug_assertions)]
                    next: epoch::Atomic::null(),
                },
            );

            #[cfg(debug_assertions)]
            {
                // Insert at the head of the global list using a lock-free CAS loop.
                let guard = &epoch::pin();
                let mut head = GLOBAL_ALLOC_LIST.load(Ordering::Relaxed, guard);
                loop {
                    (*raw).next.store(head, Ordering::Relaxed);
                    match GLOBAL_ALLOC_LIST.compare_exchange(
                        head,
                        epoch::Shared::from(raw as *const DiagnosticHeader),
                        Ordering::Release,
                        Ordering::Relaxed,
                        guard,
                    ) {
                        Ok(_) => break,
                        Err(e) => head = e.current,
                    }
                }

                // Write the footer canary immediately after the user region.
                let footer = (raw as *mut u8).add(header_size + size) as *mut u32;
                std::ptr::write_unaligned(footer, FOOTER_CANARY);
            }
        }

        // Return a pointer to the first byte of the user region.
        Ok(VMPtr((raw as usize) + header_size))
    }

    pub(crate) fn heap_free(&self, ptr: VMPtr) -> Result<(), TrapCode> {
        // free(null) is a no-op by convention.
        if ptr.is_null() {
            return Ok(());
        }
        // Freeing a stack-allocated pointer is always wrong.
        if ptr.is_stack() || ptr.is_external() {
            return Err(TrapCode::BadFree);
        }

        let header_size = std::mem::size_of::<DiagnosticHeader>();
        let header_ptr = (ptr.0 - header_size) as *mut DiagnosticHeader;
        #[cfg(debug_assertions)]
        {
            self.heap_allocs
                .write()
                .expect("lock should not fail")
                .remove(&(header_ptr as usize));
        }

        // SAFETY: every heap VMPtr was produced by `heap_alloc`, which placed a
        // `DiagnosticHeader` exactly `header_size` bytes before the user region.
        unsafe {
            let magic = (*header_ptr).magic;
            if magic == FREED_MAGIC {
                // The header was already invalidated by a prior free.
                return Err(TrapCode::DoubleFree);
            }
            if magic != HEAP_MAGIC {
                // Wild pointer or severe corruption (e.g. underflow write).
                return Err(TrapCode::HeapCorruption);
            }

            let size = (*header_ptr).size;
            let orig_align = (*header_ptr).align;

            #[cfg(debug_assertions)]
            {
                // Validate the footer canary *before* poisoning; a corrupt canary
                // means the program wrote past the end of the allocation.
                let footer = (header_ptr as *mut u8).add(header_size + size) as *const u32;
                if std::ptr::read_unaligned(footer) != FOOTER_CANARY {
                    return Err(TrapCode::HeapCorruption);
                }
                // Poison the user region so dangling reads produce obvious garbage.
                std::ptr::write_bytes(ptr.0 as *mut u8, 0x6B, size);
            }

            // Stamp FREED_MAGIC *before* deferring deallocation.  Any subsequent
            // access through a stale VMPtr will now observe FREED_MAGIC in
            // `verify_access` and trap `UseAfterFree`.
            (*header_ptr).magic = FREED_MAGIC;

            let s_ptr = header_ptr as usize;
            let allocator = self.allocator.clone();
            let footer_sz = if cfg!(debug_assertions) {
                std::mem::size_of::<u32>()
            } else {
                0
            };
            let total = header_size + size + footer_sz;

            // Defer physical deallocation until all epoch readers that might
            // hold a reference into this region have passed through a grace period.
            let guard = &epoch::pin();
            guard.defer(move || {
                let raw = s_ptr as *mut u8;
                // SAFETY: `orig_align` is the exact value passed to `from_size_align`
                // in `heap_alloc`, and `total` is computed identically.
                let layout = std::alloc::Layout::from_size_align_unchecked(total, orig_align);
                allocator.dealloc(raw, layout);
            });

            // Flush so freed memory is not retained past the current safepoint.
            guard.flush();
        }
        Ok(())
    }

    /// C-`realloc` semantics:
    /// * `ptr` null   -> equivalent to `heap_alloc(new_size, align, pc)`
    /// * `new_size` 0 -> equivalent to `heap_free(ptr)`, returns null
    /// * failure      -> returns `Err`; the original allocation is untouched
    pub(crate) fn heap_realloc(
        &self,
        ptr: VMPtr,
        new_size: usize,
        align: usize,
        pc: usize,
    ) -> Result<VMPtr, TrapCode> {
        if ptr.is_external() {
            return Err(TrapCode::BadRealloc);
        }

        if ptr.is_null() {
            return self.heap_alloc(new_size, align, pc);
        }
        if new_size == 0 {
            self.heap_free(ptr)?;
            return Ok(VMPtr(0));
        }

        let header_size = std::mem::size_of::<DiagnosticHeader>();
        // SAFETY: ptr is non-null heap pointer, header is valid (checked below).
        let old_size = unsafe {
            let h = &*((ptr.0 - header_size) as *const DiagnosticHeader);
            match h.magic {
                FREED_MAGIC => return Err(TrapCode::UseAfterFree),
                HEAP_MAGIC => h.size,
                _ => return Err(TrapCode::HeapCorruption),
            }
        };

        // Allocate first so the original is untouched on failure.
        let new_ptr = self.heap_alloc(new_size, align, pc)?;
        let copy_len = old_size.min(new_size);
        // SAFETY: both regions are valid and non-overlapping (fresh allocation).
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.0 as *const u8, new_ptr.0 as *mut u8, copy_len);
        }
        // The old allocation is known-valid; ignore the Result (cannot fail).
        let _ = self.heap_free(ptr);
        Ok(new_ptr)
    }

    // =========================================================================
    // MARK: BoundsCheck instruction
    // =========================================================================

    /// Implements the `BoundsCheck` VM instruction.
    ///
    /// Traps `OutOfBounds` when `[offset .. offset+access_size)` lies outside
    /// the valid range for `ptr`.  For heap pointers the allocation's recorded
    /// size is used; for stack pointers `region_size` (the size operand from
    /// `AllocStack`) is used.
    pub(crate) fn op_bounds_check(
        &self,
        ptr: VMPtr,
        region_size: usize,
        offset: usize,
        access_size: usize,
    ) -> Result<(), TrapCode> {
        let end = offset
            .checked_add(access_size)
            .ok_or(TrapCode::OutOfBounds)?;

        if ptr.is_stack() {
            // For stack pointers the caller supplies the allocation's total size as
            // `region_size` (it is emitted as an immediate by the frontend).
            if end > region_size {
                return Err(TrapCode::OutOfBounds);
            }
        } else if ptr.is_external() {
            // No bound checking since we don't know anything about it.
        } else {
            let header_size = std::mem::size_of::<DiagnosticHeader>();
            // SAFETY: every heap VMPtr has a DiagnosticHeader at ptr.0 - header_size.
            let header = unsafe { &*((ptr.0 - header_size) as *const DiagnosticHeader) };

            if header.magic == FREED_MAGIC {
                return Err(TrapCode::UseAfterFree);
            }
            if header.magic != HEAP_MAGIC {
                return Err(TrapCode::HeapCorruption);
            }
            // Use the tighter of the caller's view and the actual allocation size.
            let effective = region_size.min(header.size);
            if end > effective {
                return Err(TrapCode::OutOfBounds);
            }
        }
        Ok(())
    }

    // =========================================================================
    // MARK: Stack allocation
    // =========================================================================

    pub(crate) fn alloc_stack(&self, size: usize, align: usize) -> Result<VMPtr, TrapCode> {
        let mut stack = self.stack.write().expect("lock should not fail");

        let base_addr = stack.base_ptr() as usize;
        let current_addr = base_addr + stack.cursor;

        // Round up to the requested alignment.
        let aligned_addr = current_addr
            .checked_add(align - 1)
            .ok_or(TrapCode::StackOverflow)?
            & !(align - 1);
        let offset = aligned_addr - base_addr;

        if offset
            .checked_add(size)
            .map_or(true, |end| end > stack.size())
        {
            return Err(TrapCode::StackOverflow);
        }

        stack.cursor = offset + size;
        stack.update_peak();

        // Encode the allocation as an offset from the stack base with the
        // domain-tag MSB set so `is_stack()` identifies it correctly.
        Ok(VMPtr(offset | STACK_TAG))
    }

    /// Save the current stack cursor so all allocations above it can be
    /// reclaimed atomically via `stack_restore`.
    pub(crate) fn stack_checkpoint(&self) -> StackCheckpoint {
        let stack = self.stack.read().expect("lock should not fail");
        StackCheckpoint(stack.cursor)
    }

    /// Restore the stack cursor to a previously saved checkpoint, reclaiming
    /// all frame-scoped allocations made after that point.
    pub(crate) fn stack_restore(&self, checkpoint: StackCheckpoint) -> Result<(), TrapCode> {
        let mut stack = self.stack.write().expect("lock should not fail");
        if checkpoint.0 > stack.cursor {
            return Err(TrapCode::StackOverflow);
        }
        stack.cursor = checkpoint.0;
        Ok(())
    }
}

/// A single recorded leak, collected before printing so we can sort and group.
#[cfg(debug_assertions)]
#[derive(Debug)]
struct LeakRecord {
    /// Address of the user region (what the VM code held as a VMPtr).
    user_addr: usize,
    /// Allocation size in bytes (user region only, excludes header/footer).
    size: usize,
    /// PC of the HeapAlloc instruction that produced this allocation.
    pc: usize,
}

#[cfg(debug_assertions)]
fn fmt_bytes(n: usize) -> String {
    if n < 1024 {
        format!("{} B", n)
    } else if n < 1024 * 1024 {
        format!("{:.1} KiB ({} B)", n as f64 / 1024.0, n)
    } else {
        format!("{:.2} MiB ({} B)", n as f64 / (1024.0 * 1024.0), n)
    }
}

impl VMContext {
    /// Collect all live allocations owned by *this* context into a sorted vec.
    /// Sorted by descending size so the biggest leaks surface first.
    #[cfg(debug_assertions)]
    fn collect_leaks(&self) -> Vec<LeakRecord> {
        let header_size = std::mem::size_of::<DiagnosticHeader>();
        let allocs = self.heap_allocs.read().expect("lock should not fail");

        let mut records: Vec<LeakRecord> = allocs
            .iter()
            .filter_map(|&raw_header_addr| {
                // SAFETY: every address in heap_allocs was inserted by heap_alloc
                // and removed by heap_free, so it is still a valid DiagnosticHeader.
                let header = unsafe { &*(raw_header_addr as *const DiagnosticHeader) };
                // Sanity-check the magic; corrupted headers are reported separately.
                if header.magic != HEAP_MAGIC {
                    return None;
                }
                Some(LeakRecord {
                    user_addr: raw_header_addr + header_size,
                    size: header.size,
                    pc: header.pc_owner,
                })
            })
            .collect();

        // Biggest leaks first; break ties by PC for stable output.
        records.sort_unstable_by(|a, b| b.size.cmp(&a.size).then(a.pc.cmp(&b.pc)));
        records
    }

    /// Print a detailed leak report for allocations owned by this context.
    /// Groups leaks by allocation site (PC) and shows per-site totals.
    #[cfg(debug_assertions)]
    pub(crate) fn report_leaks(&self) {
        let records = self.collect_leaks();

        if records.is_empty() {
            println!("[vm] No heap leaks detected.");
            return;
        }

        let total_count = records.len();
        let total_bytes: usize = records.iter().map(|r| r.size).sum();

        println!();
        println!("┌─────────────────────────────────────────────────────────────────┐");
        println!("│                      VM Heap Leak Report                        │");
        println!("├──────────────────────────┬───────────────┬───────────────────────┤");
        println!("│ User Address             │ Size          │ Alloc PC              │");
        println!("├──────────────────────────┼───────────────┼───────────────────────┤");

        for r in &records {
            println!(
                "│ 0x{:<22X} │ {:<13} │ 0x{:<19X} │",
                r.user_addr,
                fmt_bytes(r.size),
                r.pc,
            );
        }

        println!("├──────────────────────────┴───────────────┴───────────────────────┤");

        // Group by PC to show which allocation sites are responsible for the most waste.
        let mut by_pc: Vec<(usize, usize, usize)> = {
            // (pc, count, total_bytes)
            let mut map: std::collections::BTreeMap<usize, (usize, usize)> =
                std::collections::BTreeMap::new();
            for r in &records {
                let e = map.entry(r.pc).or_insert((0, 0));
                e.0 += 1;
                e.1 += r.size;
            }
            map.into_iter().map(|(pc, (c, b))| (pc, c, b)).collect()
        };
        // Sort by descending bytes so worst offenders are first.
        by_pc.sort_unstable_by(|a, b| b.2.cmp(&a.2));

        println!("│ By allocation site:                                              │");
        for (pc, count, bytes) in &by_pc {
            let pct = (*bytes as f64 / total_bytes as f64) * 100.0;
            println!(
                "│   PC 0x{:016X}  {:>4} alloc(s)  {:>16}  ({:5.1}%)  │",
                pc,
                count,
                fmt_bytes(*bytes),
                pct,
            );
        }

        println!("├──────────────────────────────────────────────────────────────────┤");
        println!(
            "│  TOTAL: {} leak(s)  —  {}{}│",
            total_count,
            fmt_bytes(total_bytes),
            // pad to keep the box width fixed
            " ".repeat(
                (47usize).saturating_sub(
                    fmt_bytes(total_bytes).len() + format!("{}", total_count).len()
                )
            ),
        );
        println!("└──────────────────────────────────────────────────────────────────┘");
        println!();
    }
}

#[cfg(debug_assertions)]
impl Drop for VMContext {
    fn drop(&mut self) {
        let count = self.heap_allocs.read().expect("lock should not fail").len();

        if count == 0 {
            return;
        }

        // Print the full report rather than just a count — the extra context
        // (per-site grouping, sizes, PCs) is far more actionable.
        eprintln!(
            "[vm] WARNING: VMContext dropped with {} live heap allocation(s):",
            count
        );
        self.report_leaks();
    }
}

// =============================================================================
// MARK: verify_access / verify_atomic_access
// =============================================================================

impl VMContext {
    /// Validate that `[ptr .. ptr+len)` is a legal read/write range and return
    /// the resolved host pointer.
    ///
    /// Checks (in order): null, domain-specific bounds, and (heap only)
    /// magic — catching use-after-free on every load/store in debug builds.
    unsafe fn verify_access(&self, ptr: VMPtr, len: usize) -> Result<*mut u8, TrapCode> {
        let untagged = ptr.untagged();
        if untagged == 0 {
            return Err(TrapCode::NullDeref);
        }

        if ptr.is_stack() {
            let stack = self.stack.read().expect("lock should not fail");
            if untagged
                .checked_add(len)
                .map_or(true, |end| end > stack.cursor)
            {
                return Err(TrapCode::OutOfBounds);
            }
            Ok(stack.base_ptr().add(untagged))
        } else if ptr.is_external() {
            Ok(untagged as *mut u8)
        } else {
            let header_size = std::mem::size_of::<DiagnosticHeader>();
            let header = &*((ptr.0 - header_size) as *const DiagnosticHeader);

            // Magic check is present in all builds because `magic` is always stored.
            if header.magic == FREED_MAGIC {
                return Err(TrapCode::UseAfterFree);
            }
            if header.magic != HEAP_MAGIC {
                return Err(TrapCode::HeapCorruption);
            }
            if len > header.size {
                return Err(TrapCode::OutOfBounds);
            }
            Ok(ptr.0 as *mut u8)
        }
    }

    pub(crate) fn verify_atomic_access(
        &self,
        ptr: VMPtr,
        size: usize,
    ) -> Result<*mut u8, TrapCode> {
        // Map misalignment to OutOfBounds; there is no dedicated alignment-fault
        // trap code and OutOfBounds is the closest semantic match.
        if ptr.untagged() % size != 0 {
            return Err(TrapCode::OutOfBounds);
        }
        unsafe { self.verify_access(ptr, size) }
    }
}

// =============================================================================
// MARK: Typed load / store (impl_mem_ops)
// =============================================================================

macro_rules! impl_mem_ops {
    ($($t:ty),*) => {$(
        paste::item! {
            pub(crate) fn [<load_ $t>](&self, ptr: VMPtr) -> Result<$t, TrapCode> {
                unsafe {
                    let p = self.verify_access(ptr, std::mem::size_of::<$t>())? as *const $t;
                    Ok(std::ptr::read_unaligned(p))
                }
            }
            pub(crate) fn [<store_ $t>](&self, ptr: VMPtr, val: $t) -> Result<(), TrapCode> {
                unsafe {
                    let p = self.verify_access(ptr, std::mem::size_of::<$t>())? as *mut $t;
                    std::ptr::write_unaligned(p, val);
                    Ok(())
                }
            }
        }
    )*};
}

impl VMContext {
    impl_mem_ops!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);
}

// =============================================================================
// MARK: Bulk memory helpers
// =============================================================================

impl VMContext {
    pub fn load_bytes(&self, ptr: VMPtr, dest: &mut [u8]) -> Result<(), TrapCode> {
        unsafe {
            let src = self.verify_access(ptr, dest.len())?;
            std::ptr::copy_nonoverlapping(src, dest.as_mut_ptr(), dest.len());
            Ok(())
        }
    }

    pub fn store_bytes(&self, ptr: VMPtr, src: &[u8]) -> Result<(), TrapCode> {
        unsafe {
            let dst = self.verify_access(ptr, src.len())?;
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
            Ok(())
        }
    }

    pub fn fill_bytes(&self, ptr: VMPtr, value: u8, len: usize) -> Result<(), TrapCode> {
        unsafe {
            let dst = self.verify_access(ptr, len)?;
            std::ptr::write_bytes(dst, value, len);
            Ok(())
        }
    }

    pub fn mem_copy(&self, dst: VMPtr, src: VMPtr, size: usize) -> Result<(), TrapCode> {
        unsafe {
            let d = self.verify_access(dst, size)?;
            let s = self.verify_access(src, size)?;
            std::ptr::copy_nonoverlapping(s, d, size);
            Ok(())
        }
    }

    pub fn mem_move(&self, dst: VMPtr, src: VMPtr, size: usize) -> Result<(), TrapCode> {
        unsafe {
            let d = self.verify_access(dst, size)?;
            let s = self.verify_access(src, size)?;
            std::ptr::copy(s, d, size); // handles overlap
            Ok(())
        }
    }
}
impl VMContext {
    pub fn reset(&mut self) {
        self.allocator.reset();
        let mut stack = self.stack.write().expect("lock should not fail");
        stack.cursor = 0;
    }
}

// =============================================================================
// MARK: VMAllocator + GlobalVMAlloc
// =============================================================================

pub trait VMAllocator: Send + Sync {
    fn alloc(&self, layout: std::alloc::Layout) -> *mut u8;
    fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout);
    fn reset(&self) {}
}

pub struct GlobalVMAlloc;
impl VMAllocator for GlobalVMAlloc {
    fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        unsafe { std::alloc::alloc(layout) }
    }
    fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::dealloc(ptr, layout) }
    }
}

// =============================================================================
// MARK: StackCheckpoint
// =============================================================================

/// Opaque cursor value returned by `VMContext::stack_checkpoint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StackCheckpoint(usize);
