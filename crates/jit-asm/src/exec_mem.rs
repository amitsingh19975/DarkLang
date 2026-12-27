//! Cross-OS executable JIT memory (`ExecMem`) and per-thread stack-headroom query.

/// Owned executable code mapping (`W^X` safe), unmapped on drop.
pub struct ExecMem {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `ExecMem` holds an immutable RX code page whose lifetime is tied to `self`.
unsafe impl Send for ExecMem {}
unsafe impl Sync for ExecMem {}

impl ExecMem {
    /// Allocates an executable mapping, copies `bytes` into it, flips to RX, and invalidates
    /// the instruction cache. Returns `None` if the OS refuses executable mapping.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return None;
        }
        alloc_exec(bytes)
    }

    /// Raw entry pointer to the start of the mapped machine code.
    #[inline(always)]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Length of the mapped region in bytes.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for ExecMem {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            free_exec(self.ptr, self.len);
        }
    }
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *mut libc::c_void, len: usize);
    fn pthread_self() -> libc::pthread_t;
    fn pthread_get_stackaddr_np(thread: libc::pthread_t) -> *mut libc::c_void;
    fn pthread_get_stacksize_np(thread: libc::pthread_t) -> usize;
}

#[cfg(target_os = "macos")]
fn alloc_exec(bytes: &[u8]) -> Option<ExecMem> {
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
    let map_len = (bytes.len() + page_size - 1) & !(page_size - 1);
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED || ptr.is_null() {
        return None;
    }
    unsafe {
        #[cfg(target_arch = "aarch64")]
        pthread_jit_write_protect_np(0);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, bytes.len());
        #[cfg(target_arch = "aarch64")]
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(ptr, bytes.len());
    }
    Some(ExecMem {
        ptr: ptr as *mut u8,
        len: map_len,
    })
}

#[cfg(all(unix, not(target_os = "macos")))]
fn alloc_exec(bytes: &[u8]) -> Option<ExecMem> {
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
    let map_len = (bytes.len() + page_size - 1) & !(page_size - 1);
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED || ptr.is_null() {
        return None;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, bytes.len());
        if libc::mprotect(ptr, map_len, libc::PROT_READ | libc::PROT_EXEC) != 0 {
            libc::munmap(ptr, map_len);
            return None;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe extern "C" {
                fn __clear_cache(start: *mut libc::c_void, end: *mut libc::c_void);
            }
            __clear_cache(ptr, (ptr as *mut u8).add(bytes.len()) as *mut libc::c_void);
        }
        #[cfg(all(target_arch = "riscv64", target_os = "linux"))]
        {
            // SYS_riscv_flush_icache = 259 (arch-specific Linux syscall; avoids libgcc `__clear_cache` on musl).
            const SYS_RISCV_FLUSH_ICACHE: libc::c_long = 259;
            let end = (ptr as *mut u8).add(bytes.len()) as *mut libc::c_void;
            libc::syscall(SYS_RISCV_FLUSH_ICACHE, ptr, end, 0usize);
            core::arch::asm!("fence.i", options(nostack, preserves_flags));
        }
        #[cfg(all(target_arch = "riscv64", not(target_os = "linux")))]
        {
            core::arch::asm!("fence.i", options(nostack, preserves_flags));
        }
    }
    Some(ExecMem {
        ptr: ptr as *mut u8,
        len: map_len,
    })
}

#[cfg(not(unix))]
fn alloc_exec(_bytes: &[u8]) -> Option<ExecMem> {
    None
}

#[cfg(unix)]
fn free_exec(ptr: *mut u8, len: usize) {
    unsafe {
        libc::munmap(ptr as *mut libc::c_void, len);
    }
}

#[cfg(not(unix))]
fn free_exec(_ptr: *mut u8, _len: usize) {}

/// Returns how many native frames of `frame_bytes` fit safely on the current thread's stack,
/// leaving 64 KB of headroom so small-stack threads cleanly bail out to a heap-backed VM.
pub fn safe_stack_depth(frame_bytes: usize) -> usize {
    let frame_bytes = frame_bytes.max(16);
    #[cfg(target_os = "macos")]
    {
        let marker = 0usize;
        let cur = &marker as *const usize as usize;
        unsafe {
            let th = pthread_self();
            let top = pthread_get_stackaddr_np(th) as usize;
            let size = pthread_get_stacksize_np(th);
            let bottom = top.saturating_sub(size);
            let avail = cur.saturating_sub(bottom).saturating_sub(64 * 1024);
            (avail / frame_bytes).min(16_384)
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = frame_bytes;
        512
    }
}
