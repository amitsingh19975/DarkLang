use std::sync::atomic::{AtomicUsize, Ordering};

use crate::dual_mapped_arena::align_up;

pub struct DataRegion {
    capacity: usize,
    cursor: AtomicUsize,
    _backing: memmap2::MmapMut,
    is_huge: bool,
}

impl DataRegion {
    pub fn new(capacity: usize) -> std::io::Result<Self> {
        // 1. Try Huge Pages first (2MB is the common denominator for x86/ARM)
        #[cfg(target_os = "linux")]
        {
            const HUGE_PAGE_SZ: usize = 2 * 1024 * 1024;
            let huge_capacity = align_up(capacity, HUGE_PAGE_SZ);
            let mut opts = memmap2::MmapOptions::new();
            // MAP_HUGETLB | MAP_HUGE_2MB (0x40000 | (21 << 26))
            opts.custom_flags(libc::MAP_HUGETLB | (21 << libc::MAP_HUGE_SHIFT));

            if let Ok(mmap) = opts.len(huge_capacity).map_anon() {
                return Ok(Self {
                    capacity: huge_capacity,
                    cursor: AtomicUsize::new(0),
                    _backing: mmap,
                    is_huge: true,
                });
            }
            // If we reach here, MAP_HUGETLB failed (likely no pre-allocated pages)
            // Fall through to standard allocation...
        }

        // 2. Fallback: Standard Page Allocation
        let std_page_sz = region::page::size();
        let std_capacity = align_up(capacity, std_page_sz);

        let mmap = memmap2::MmapOptions::new().len(std_capacity).map_anon()?;

        Ok(Self {
            capacity: std_capacity,
            cursor: AtomicUsize::new(0),
            _backing: mmap,
            is_huge: false,
        })
    }

    /// Returns the base pointer of the region.
    #[inline(always)]
    pub fn base_ptr(&self) -> *mut u8 {
        self._backing.as_ptr() as *mut u8
    }

    /// Atomic allocation within the region.
    pub fn alloc(&self, size: usize, align: usize) -> *mut u8 {
        let mut current = self.cursor.load(Ordering::Relaxed);
        loop {
            let aligned = align_up(current, align);
            if aligned + size > self.capacity {
                panic!(
                    "JIT Data/BSS Region Full: capacity {}, requested {}",
                    self.capacity,
                    aligned + size
                );
            }

            // Atomic CAS to ensure thread-safety for concurrent emitters
            match self.cursor.compare_exchange_weak(
                current,
                aligned + size,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return unsafe { self.base_ptr().add(aligned) },
                Err(updated) => current = updated,
            }
        }
    }

    pub fn len(&self) -> usize {
        self.cursor.load(Ordering::Relaxed)
    }

    pub fn remaining(&self) -> usize {
        self.capacity.saturating_sub(self.len())
    }

    pub fn is_huge(&self) -> bool {
        self.is_huge
    }

    /// Returns a slice of the INITIALIZED portion of the arena.
    /// Uses Relaxed loading because the data itself is protected by
    /// the memory barriers in the 'alloc' function.
    pub fn as_slice(&self) -> &[u8] {
        let len = self.cursor.load(Ordering::Acquire);
        unsafe { std::slice::from_raw_parts(self.base_ptr(), len) }
    }

    /// Returns a mutable slice of the INITIALIZED portion.
    /// WARNING: Only call this if you have exclusive access (e.g., during a seal phase).
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe {
            let len = self.cursor.load(Ordering::Acquire);
            std::slice::from_raw_parts_mut(self.base_ptr(), len)
        }
    }

    /// Returns a slice of a specific allocated range.
    /// Perfect for back-patching or reading constants.
    pub unsafe fn range_slice(&self, offset: usize, len: usize) -> &[u8] {
        unsafe {
            assert!(offset + len <= self.cursor.load(Ordering::Acquire));
            std::slice::from_raw_parts(self.base_ptr().add(offset), len)
        }
    }

    /// Zeroes out the memory that has been allocated so far.
    /// Best used when resetting the VM state.
    pub fn zero_initialized(&self) {
        let len = self.cursor.load(Ordering::Acquire);
        if len > 0 {
            unsafe {
                std::ptr::write_bytes(self.base_ptr(), 0, len);
            }
        }
    }

    /// Zeroes the entire capacity of the region.
    /// Use this on startup to force the kernel to commit physical pages (Pre-faulting).
    pub fn zero_all(&self) {
        unsafe {
            std::ptr::write_bytes(self.base_ptr(), 0, self.capacity);
        }
    }

    /// Optimized reset: Zeroes the used portion and resets the cursor.
    pub fn reset_and_zero(&self) {
        self.zero_initialized();
        self.cursor.store(0, Ordering::Release);
    }

    /// Allocates a stack with a Guard Page at the bottom (to catch overflows).
    /// Returns the pointer to the TOP of the stack (since stacks grow down).
    pub fn alloc_stack(&self, stack_size: usize) -> std::io::Result<*mut u8> {
        let page_sz = region::page::size();

        // 1. Align the stack size to page boundaries
        let stack_size = align_up(stack_size, page_sz);

        // 2. Allocate: Guard Page + Stack Data
        // We allocate an extra page at the "bottom" (lowest address)
        let total_needed = stack_size + page_sz;
        let base = self.alloc(total_needed, page_sz);

        unsafe {
            // 3. Mark the Guard Page as PROT_NONE (No Access)
            // This is the first page of the allocated block.
            region::protect(base, page_sz, region::Protection::NONE)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

            // 4. Zero out the actual stack data (BSS style)
            let stack_data_ptr = base.add(page_sz);
            std::ptr::write_bytes(stack_data_ptr, 0, stack_size);

            // 5. Return the pointer to the end of the stack.
            // On x86_64 and ARM64, the stack grows DOWN.
            // The Stack Pointer (SP) should start at the highest address.
            Ok(stack_data_ptr.add(stack_size))
        }
    }
}
