use std::sync::atomic::{AtomicUsize, Ordering};

pub struct DualMappedArena {
    rw: *mut u8,
    rx: *const u8,
    capacity: usize,
    cursor: AtomicUsize,
    _backing: ArenaBacking,
}

enum ArenaBacking {
    #[cfg(unix)]
    Mmap {
        _rw: memmap2::MmapMut,
        _rx: memmap2::Mmap,
    },

    #[cfg(windows)]
    Handle(isize), // Win32 HANDLE — closed on Drop
}

impl DualMappedArena {
    pub fn new(capacity: usize) -> std::io::Result<Self> {
        let capacity = align_up(capacity, page_size());

        #[cfg(unix)]
        {
            let file = anon_file::create(capacity)?;
            let mut rw_map = unsafe { memmap2::MmapOptions::new().len(capacity).map_mut(&file)? };
            let rx_map = unsafe { memmap2::MmapOptions::new().len(capacity).map_exec(&file)? };

            let rw = rw_map.as_mut_ptr();
            let rx = rx_map.as_ptr();
            Ok(Self {
                rw,
                rx,
                capacity,
                cursor: AtomicUsize::new(0),
                _backing: ArenaBacking::Mmap {
                    _rw: rw_map,
                    _rx: rx_map,
                },
            })
        }

        #[cfg(windows)]
        {
            let (rw, rx, handle) = unsafe { dual_map_windows::create(capacity)? };
            Ok(Self {
                rw,
                rx,
                capacity,
                cursor: AtomicUsize::new(0),
                _backing: ArenaBacking::Handle(handle),
            })
        }
    }

    pub fn assert_rx_protection(&self) {
        let info = region::query(self.rx).unwrap();
        assert!(
            info.is_executable(),
            "rx mapping is not executable: {:?}",
            info
        );
    }

    pub fn seal_single_map(ptr: *mut u8, len: usize) {
        unsafe {
            region::protect(ptr, len, region::Protection::READ_EXECUTE).unwrap();
        }
    }

    pub fn rw_slice(&self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.rw, self.capacity) }
    }

    pub unsafe fn as_fn<F: Copy>(&self) -> F {
        unsafe {
            assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<*const ()>());
            // Ensure memory is synchronized before execution
            std::sync::atomic::fence(Ordering::SeqCst);
            std::ptr::read(&self.rx as *const *const u8 as *const F)
        }
    }

    pub fn push(&self, byte: u8) -> Result<(), ArenaError> {
        let offset = self.cursor.fetch_add(1, Ordering::Relaxed);
        if offset >= self.capacity {
            self.cursor.fetch_sub(1, Ordering::Relaxed);
            return Err(ArenaError::Full {
                capacity: self.capacity,
                needed: offset + 1,
            });
        }
        unsafe { self.rw.add(offset).write(byte) };
        Ok(())
    }

    pub fn extend_from_slice(&self, bytes: &[u8]) -> Result<usize, ArenaError> {
        let len = bytes.len();
        let offset = self.cursor.fetch_add(len, Ordering::AcqRel); // Changed to AcqRel for memory visibility

        if offset + len > self.capacity {
            // Revert the allocation if it failed
            self.cursor.fetch_sub(len, Ordering::AcqRel);
            return Err(ArenaError::Full {
                capacity: self.capacity,
                needed: offset + len,
            });
        }

        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.rw.add(offset), len);
        }
        Ok(offset)
    }

    /// Append a u32 little-endian. Returns the offset it was written at.
    pub fn push_u32(&self, val: u32) -> Result<usize, ArenaError> {
        self.extend_from_slice(&val.to_le_bytes())
    }

    /// Append a u64 little-endian.
    pub fn push_u64(&self, val: u64) -> Result<usize, ArenaError> {
        self.extend_from_slice(&val.to_le_bytes())
    }

    /// Reserve `n` bytes and return a mutable slice to write into directly.
    /// Useful for emitters that want to write without an intermediate buffer.
    pub fn reserve_slice(&self, n: usize) -> Result<&mut [u8], ArenaError> {
        let offset = self.cursor.fetch_add(n, Ordering::Relaxed);
        if offset + n > self.capacity {
            self.cursor.fetch_sub(n, Ordering::Relaxed);
            return Err(ArenaError::Full {
                capacity: self.capacity,
                needed: offset + n,
            });
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.rw.add(offset), n) })
    }

    /// Overwrite 4 bytes at `offset` with `val` (little-endian).
    /// Used to back-patch branch targets and call relocations.
    pub fn patch_u32(&self, offset: usize, val: u32) {
        assert!(offset + 4 <= self.len(), "patch_u32 out of bounds");
        unsafe {
            std::ptr::copy_nonoverlapping(val.to_le_bytes().as_ptr(), self.rw.add(offset), 4);
        }
    }

    /// Overwrite 8 bytes at `offset`.
    pub fn patch_u64(&self, offset: usize, val: u64) {
        assert!(offset + 8 <= self.len(), "patch_u64 out of bounds");
        unsafe {
            std::ptr::copy_nonoverlapping(val.to_le_bytes().as_ptr(), self.rw.add(offset), 8);
        }
    }

    /// Read 4 bytes at `offset` (for relocation patching that needs the old value).
    pub fn read_u32(&self, offset: usize) -> u32 {
        assert!(offset + 4 <= self.len(), "read_u32 out of bounds");
        let mut buf = [0u8; 4];
        unsafe {
            std::ptr::copy_nonoverlapping(self.rw.add(offset), buf.as_mut_ptr(), 4);
        }
        u32::from_le_bytes(buf)
    }

    pub fn read_u64(&self, offset: usize) -> u64 {
        assert!(offset + 8 <= self.len(), "read_u64 out of bounds");
        let mut buf = [0u8; 8];
        unsafe {
            std::ptr::copy_nonoverlapping(self.rw.add(offset), buf.as_mut_ptr(), 8);
        }
        u64::from_le_bytes(buf)
    }

    /// Bytes written so far (same as Vec::len).
    pub fn len(&self) -> usize {
        self.cursor.load(Ordering::Relaxed)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn remaining(&self) -> usize {
        self.capacity.saturating_sub(self.len())
    }

    /// Reset — same as Vec::clear. Does not zero memory.
    /// Only safe if no outstanding rx pointers are still being executed.
    pub fn clear(&self) {
        self.cursor.store(0, Ordering::Relaxed);
    }

    /// Returns a mutable slice of the memory actually written so far.
    pub fn as_rw_slice(&self) -> &mut [u8] {
        let len = self.len();
        unsafe { std::slice::from_raw_parts_mut(self.rw, len) }
    }

    /// Writable view of a specific byte range.
    pub fn rw_range(&self, offset: usize, len: usize) -> &mut [u8] {
        assert!(offset + len <= self.len(), "rw_range out of bounds");
        unsafe { std::slice::from_raw_parts_mut(self.rw.add(offset), len) }
    }

    /// The executable pointer at the start of the arena.
    pub fn rx_ptr(&self) -> *const u8 {
        self.rx
    }

    /// Executable pointer at a specific byte offset.
    /// This is what you store as a function pointer after writing a function
    /// starting at `offset`.
    pub fn rx_at(&self, offset: usize) -> *const u8 {
        assert!(offset <= self.len(), "rx_at out of bounds");
        unsafe { self.rx.add(offset) }
    }

    /// Cast the executable pointer at `offset` to a typed function pointer.
    pub unsafe fn fn_ptr_at<F: Copy>(&self, offset: usize) -> F {
        unsafe {
            assert!(offset <= self.len());
            assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<*const ()>());
            let ptr = self.rx.add(offset);
            std::ptr::read(&ptr as *const *const u8 as *const F)
        }
    }

    /// Current write position — snapshot before writing a function,
    /// then use as the argument to rx_at() after.
    pub fn pos(&self) -> usize {
        self.cursor.load(Ordering::Relaxed)
    }

    /// Align the cursor to `align` bytes (must be power of two).
    /// Fills the padding bytes with the given fill value (0x00 or 0xCC for int3).
    pub fn align_to(&self, align: usize, fill: u8) -> Result<usize, ArenaError> {
        assert!(align.is_power_of_two());
        let cur = self.pos();
        let aligned = align_up(cur, align);
        let pad = aligned - cur;
        if pad > 0 {
            let slice = self.reserve_slice(pad)?;
            slice.fill(fill);
        }
        Ok(aligned)
    }

    /// Flush icache for the entire written region.
    pub fn flush_icache(&self) {
        self.flush_icache_range(0, self.len());
    }

    /// Flush icache for a specific byte range (e.g. just one compiled function).
    pub fn flush_icache_range(&self, offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        // only the aarch64 path walks the range
        #[cfg(not(target_arch = "aarch64"))]
        let _ = offset;

        #[cfg(target_arch = "x86_64")]
        {
            // x86_64 is hardware coherent between JIT writes and execution.
            // A simple compiler fence is enough to prevent reordering.
            std::sync::atomic::fence(Ordering::SeqCst);
        }

        #[cfg(target_arch = "aarch64")]
        unsafe {
            let start = self.rw.add(offset) as usize;
            let end = start + len;

            // 1. Clean Data Cache to Point of Unification (PoU)
            let mut addr = start & !63; // Assuming 64-byte line size
            while addr < end {
                std::arch::asm!("dc cvau, {x}", x = in(reg) addr);
                addr += 64;
            }
            std::arch::asm!("dsb ish"); // Data Sync Barrier

            // 2. Invalidate Instruction Cache to PoU
            addr = start & !63;
            while addr < end {
                std::arch::asm!("ic ivau, {x}", x = in(reg) addr);
                addr += 64;
            }

            // 3. Final barriers to ensure execution waits for cache ops
            std::arch::asm!("dsb ish");
            std::arch::asm!("isb"); // Instruction Sync Barrier (CRITICAL)
        }
    }
}

impl Drop for DualMappedArena {
    fn drop(&mut self) {
        match &self._backing {
            #[cfg(unix)]
            ArenaBacking::Mmap { .. } => {}

            #[cfg(windows)]
            ArenaBacking::Handle(h) => unsafe {
                dual_map_windows::free(self.rw, self.rx, *h);
            },
        }
    }
}

#[derive(Debug)]
pub enum ArenaError {
    Full { capacity: usize, needed: usize },
}

impl std::fmt::Display for ArenaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArenaError::Full { capacity, needed } => {
                write!(f, "code arena full: capacity={capacity}, needed={needed}")
            }
        }
    }
}
impl std::error::Error for ArenaError {}

pub fn page_size() -> usize {
    // `region` crate exposes this cleanly.
    region::page::size()
}

pub fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

#[cfg(unix)]
mod anon_file {
    use std::fs::File;
    use std::io;

    #[cfg(target_os = "linux")]
    pub fn create(size: usize) -> io::Result<File> {
        use std::os::unix::io::FromRawFd;

        let fd = unsafe {
            libc::memfd_create(b"jit\0".as_ptr() as *const libc::c_char, libc::MFD_CLOEXEC)
        };

        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let file = unsafe { File::from_raw_fd(fd) };
        file.set_len(size as u64)?;
        Ok(file)
    }

    #[cfg(target_os = "macos")]
    pub fn create(size: usize) -> io::Result<File> {
        use std::os::unix::io::FromRawFd;

        let name = format!("/jit_{}\0", unsafe { libc::getpid() });

        let fd = unsafe {
            libc::shm_open(
                name.as_ptr() as *const libc::c_char,
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                0o600,
            )
        };

        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        unsafe {
            libc::shm_unlink(name.as_ptr() as *const libc::c_char);
        }
        let file = unsafe { File::from_raw_fd(fd) };
        file.set_len(size as u64)?;
        Ok(file)
    }
}

#[cfg(windows)]
mod dual_map_windows {
    use std::io;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::*;

    /// On Windows we bypass the File entirely and call CreateFileMapping
    /// directly, since memmap2's map_mut/map_exec don't share a backing object.
    /// Returns (rw_ptr, rx_ptr, handle) — caller must keep handle alive.
    pub unsafe fn create(size: usize) -> io::Result<(*mut u8, *const u8, isize)> {
        // Anonymous section backed by the system paging file.
        let handle = CreateFileMapping(
            INVALID_HANDLE_VALUE as _, // no file — paging file backed
            std::ptr::null(),          // default security
            PAGE_EXECUTE_READWRITE,    // section perms (superset of both views)
            (size >> 32) as u32,
            (size & 0xFFFF_FFFF) as u32,
            std::ptr::null(), // anonymous — no name
        );

        if handle == 0 {
            return Err(io::Error::last_os_error());
        }

        // Writable view.
        let rw = MapViewOfFile(handle, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, size);

        if rw.Value.is_null() {
            CloseHandle(handle);
            return Err(io::Error::last_os_error());
        }

        // Executable view — same section, different address, same pages.
        let rx = MapViewOfFile(handle, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, size);
        if rx.Value.is_null() {
            UnmapViewOfFile(rw);
            CloseHandle(handle);
            return Err(io::Error::last_os_error());
        }

        Ok((rw.Value as *mut u8, rx.Value as *const u8, handle))
    }

    pub unsafe fn free(rw: *mut u8, rx: *const u8, handle: isize) {
        UnmapViewOfFile(
            windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                Value: rw as *mut _,
            },
        );
        UnmapViewOfFile(
            windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                Value: rx as *mut _,
            },
        );
        CloseHandle(handle);
    }
}
