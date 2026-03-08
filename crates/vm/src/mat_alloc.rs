use std::alloc::Layout;

use dark_lang_features::cpu::get_cache_line_size;

pub(crate) struct Slab<const BLOCK_SIZE: usize> {
    pool: *mut u8,
    num_blocks: usize,
    stride: usize,
    free_list: Vec<usize>,
}

impl<const BLOCK_SIZE: usize> Slab<BLOCK_SIZE> {
    pub(crate) fn new(num_blocks: usize) -> Self {
        let align = get_cache_line_size();

        // Stride is the physical distance between blocks
        let stride = (BLOCK_SIZE + align - 1) & !(align - 1);

        // We must allocate (num_blocks * stride) total bytes
        let total_size = num_blocks * stride;
        let layout = std::alloc::Layout::from_size_align(total_size, align).unwrap();
        let pool = unsafe { std::alloc::alloc(layout) };

        let mut free_list = Vec::with_capacity(num_blocks);
        for i in (0..num_blocks).rev() {
            free_list.push(i * stride);
        }

        Self {
            pool,
            num_blocks,
            stride,
            free_list,
        }
    }

    pub fn alloc(&mut self) -> Option<*mut u8> {
        self.free_list
            .pop()
            .map(|offset| unsafe { self.pool.add(offset) })
    }

    pub fn free(&mut self, ptr: *mut u8) -> bool {
        if self.contains(ptr) {
            let offset = unsafe { ptr.offset_from(self.pool) as usize };
            self.free_list.push(offset);
            return true;
        }
        false
    }

    pub fn contains(&self, ptr: *mut u8) -> bool {
        let ptr_addr = ptr as usize;
        let start = self.pool as usize;
        let end = self.pool as usize + (self.num_blocks * self.stride);
        ptr_addr >= start && ptr_addr < end
    }
}

impl<const BLOCK_SIZE: usize> Drop for Slab<BLOCK_SIZE> {
    fn drop(&mut self) {
        let align = get_cache_line_size();
        let layout =
            std::alloc::Layout::from_size_align(self.num_blocks * self.stride, align).unwrap();
        unsafe { std::alloc::dealloc(self.pool, layout) };
    }
}

/// The Main Allocator for the Dark-Lang VM.
pub struct MatrixBlockAllocator {
    slab8: Slab<1>,    // 8-bit
    slab16: Slab<2>,   // 16-bit
    slab32: Slab<4>,   // 32-bit
    slab64: Slab<8>,   // 64-bit
    slab128: Slab<16>, // 128-bit
    slab256: Slab<32>, // 256-bit
    slab512: Slab<64>, // 512-bit
    /// Persistent cache for non-slab allocations
    /// Stores: (Pointer, Total Capacity, Alignment)
    reusable_heap: Vec<(*mut u8, Layout)>,
    /// Currently active heap allocations
    active_heap: Vec<(*mut u8, Layout)>,
}

impl MatrixBlockAllocator {
    pub fn new(num_blocks_per_slab: usize) -> Self {
        Self {
            slab8: Slab::new(num_blocks_per_slab),
            slab16: Slab::new(num_blocks_per_slab),
            slab32: Slab::new(num_blocks_per_slab),
            slab64: Slab::new(num_blocks_per_slab),
            slab128: Slab::new(num_blocks_per_slab),
            slab256: Slab::new(num_blocks_per_slab),
            slab512: Slab::new(num_blocks_per_slab),
            reusable_heap: Vec::new(),
            active_heap: Vec::new(),
        }
    }

    /// Internal helper to find the best physical memory source
    fn perform_allocation(&mut self, rows: u16, cols: u16) -> Option<*mut u8> {
        let size = (rows as usize) * (cols as usize);

        let line_cache = get_cache_line_size();
        // 1. Try Slabs first (Fastest O(1))
        let ptr = match size {
            1 => self.slab8.alloc(),
            2 => self.slab16.alloc(),
            4 => self.slab32.alloc(),
            8 => self.slab64.alloc(),
            16 => self.slab128.alloc(),
            32 => self.slab256.alloc(),
            64 => self.slab512.alloc(),
            _ => None,
        };

        if ptr.is_some() {
            return ptr;
        }

        // 2. Try Reusable Heap (Warm O(N))
        if let Some(pos) = self
            .reusable_heap
            .iter()
            .position(|(_, l)| l.size() >= size)
        {
            let (p, layout) = self.reusable_heap.swap_remove(pos);
            self.active_heap.push((p, layout));
            return Some(p);
        }

        // 3. System Fallback (Slowest O(syscall))
        let layout = std::alloc::Layout::from_size_align(size, line_cache).ok()?;
        let raw_ptr = unsafe { std::alloc::alloc(layout) };

        if !raw_ptr.is_null() {
            self.active_heap.push((raw_ptr, layout));
            Some(raw_ptr)
        } else {
            None
        }
    }

    pub fn alloc(&mut self, rows: u16, cols: u16) -> Option<*mut u8> {
        let ptr = self.perform_allocation(rows, cols);
        ptr
    }

    pub fn free(&mut self, ptr: *mut u8) {
        if ptr.is_null() {
            return;
        }

        // Return to Slabs
        if self.slab8.free(ptr) {
            return;
        }
        if self.slab16.free(ptr) {
            return;
        }
        if self.slab32.free(ptr) {
            return;
        }
        if self.slab64.free(ptr) {
            return;
        }
        if self.slab128.free(ptr) {
            return;
        }
        if self.slab256.free(ptr) {
            return;
        }
        if self.slab512.free(ptr) {
            return;
        }

        // Otherwise return to reusable heap
        if let Some(pos) = self.active_heap.iter().position(|(p, _)| *p == ptr) {
            let item = self.active_heap.swap_remove(pos);
            self.reusable_heap.push(item);
        }
    }

    /// Returns true if the pointer was allocated by this specific allocator instance.
    pub fn owns_ptr(&self, ptr: *mut u8) -> bool {
        if ptr.is_null() {
            return false;
        }

        // 1. Check all Slabs (Fastest O(1) range checks)
        if self.slab8.contains(ptr)
            || self.slab16.contains(ptr)
            || self.slab32.contains(ptr)
            || self.slab64.contains(ptr)
            || self.slab128.contains(ptr)
            || self.slab256.contains(ptr)
            || self.slab512.contains(ptr)
        {
            return true;
        }

        // 2. Check Active Heap (O(N))
        if self.active_heap.iter().any(|(p, _)| *p == ptr) {
            return true;
        }

        // 3. Check Reusable Heap (O(N))
        // Useful if checking ownership of a pointer that was recently freed
        if self.reusable_heap.iter().any(|(p, _)| *p == ptr) {
            return true;
        }

        false
    }
}

impl Drop for MatrixBlockAllocator {
    fn drop(&mut self) {
        for (ptr, layout) in self
            .active_heap
            .drain(..)
            .chain(self.reusable_heap.drain(..))
        {
            unsafe { std::alloc::dealloc(ptr, layout) };
        }
    }
}

use std::cell::RefCell;

thread_local! {
    // Each thread gets its own private slabs.
    // No Mutex needed, no contention, no waiting.
    pub static THREAD_ALLOCATOR: RefCell<MatrixBlockAllocator> =
        RefCell::new(MatrixBlockAllocator::new(1024));
}

// Global interface for the VM
pub(crate) fn mat_tile_alloc(rows: u16, cols: u16) -> *mut u8 {
    THREAD_ALLOCATOR.with(|alloc| {
        alloc
            .borrow_mut()
            .alloc(rows, cols)
            .expect("Dark-VM: Out of memory in MatrixBlockAllocator")
    })
}

pub(crate) fn mat_tile_free(ptr: *mut u8) {
    THREAD_ALLOCATOR.with(|alloc| {
        alloc.borrow_mut().free(ptr);
    })
}

/// Returns true if the pointer belongs to the current thread's allocator.
pub(crate) fn mat_is_local_tile(ptr: *mut u8) -> bool {
    THREAD_ALLOCATOR.with(|alloc| alloc.borrow().owns_ptr(ptr))
}
