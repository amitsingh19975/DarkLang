use crate::dual_mapped_arena::{ArenaError, DualMappedArena};

pub const MAP_DEFAULT_SIZE: usize = 16 * 1024 * 1024; // 64MiB

pub struct DualMappedVec {
    arenas: Vec<DualMappedArena>,
    arena_size: usize,
}

impl DualMappedVec {
    pub fn new(arena_size: usize) -> Self {
        Self {
            arenas: Vec::new(),
            arena_size,
        }
    }

    pub fn extend_from_slice(&mut self, bytes: &[u8]) -> Result<CodePtr, VecError> {
        if bytes.len() > self.arena_size {
            return Err(VecError::WriteTooLarge {
                write: bytes.len(),
                arena_size: self.arena_size,
            });
        }

        // Try the current arena first.
        if let Some(arena) = self.arenas.last() {
            match arena.extend_from_slice(bytes) {
                Ok(offset) => {
                    return Ok(CodePtr {
                        arena: self.arenas.len() - 1,
                        offset,
                    });
                }
                Err(ArenaError::Full { .. }) => {} // fall through → grow
            }
        }

        // No arena yet, or current arena is full — add a new one.
        self.push_arena()?;
        let arena = self.arenas.last().unwrap();
        let offset = arena
            .extend_from_slice(bytes)
            .expect("fresh arena must have space");

        Ok(CodePtr {
            arena: self.arenas.len() - 1,
            offset,
        })
    }

    pub fn grow(&mut self, capacity: usize) -> Result<(), VecError> {
        self.arenas.push(DualMappedArena::new(capacity)?);
        self.arena_size += self.arenas.last().unwrap().capacity();
        Ok(())
    }

    pub fn push(&mut self, byte: u8) -> Result<CodePtr, VecError> {
        self.extend_from_slice(&[byte])
    }

    pub fn push_u16(&mut self, val: u16) -> Result<CodePtr, VecError> {
        self.extend_from_slice(&val.to_le_bytes())
    }

    pub fn push_u32(&mut self, val: u32) -> Result<CodePtr, VecError> {
        self.extend_from_slice(&val.to_le_bytes())
    }

    pub fn push_u64(&mut self, val: u64) -> Result<CodePtr, VecError> {
        self.extend_from_slice(&val.to_le_bytes())
    }

    pub fn align_to(&mut self, align: usize, fill: u8) -> Result<CodePos, VecError> {
        assert!(align.is_power_of_two(), "align must be a power of two");
        let cur = self.pos();
        let used = self.arenas[cur.arena].pos();
        let pad = (align - (used % align)) % align;
        if pad > 0 {
            let padding = vec![fill; pad];
            self.extend_from_slice(&padding)?;
        }
        Ok(self.pos())
    }

    /// Overwrite 4 bytes at a previously written offset (e.g. branch target).
    pub fn patch_u32(&self, at: CodePtr, val: u32) {
        self.arenas[at.arena].patch_u32(at.offset, val);
    }

    /// Overwrite 8 bytes.
    pub fn patch_u64(&self, at: CodePtr, val: u64) {
        self.arenas[at.arena].patch_u64(at.offset, val);
    }

    pub fn read_u32(&self, at: CodePtr) -> u32 {
        self.arenas[at.arena].read_u32(at.offset)
    }

    pub fn read_u64(&self, at: CodePtr) -> u64 {
        self.arenas[at.arena].read_u64(at.offset)
    }

    /// Executable pointer for a CodePtr — pass this to the CPU.
    pub fn rx_at(&self, ptr: CodePtr) -> *const u8 {
        self.arenas[ptr.arena].rx_at(ptr.offset)
    }

    /// Cast a CodePtr to a typed function pointer.
    pub unsafe fn fn_ptr_at<F: Copy>(&self, ptr: CodePtr) -> F {
        unsafe { self.arenas[ptr.arena].fn_ptr_at(ptr.offset) }
    }

    /// Current write position — snapshot before emitting a function,
    /// use the result as the argument to rx_at() after.
    pub fn pos(&self) -> CodePos {
        match self.arenas.last() {
            Some(a) => CodePos {
                arena: self.arenas.len() - 1,
                offset: a.pos(),
            },
            None => CodePos {
                arena: 0,
                offset: 0,
            },
        }
    }

    /// Convert a CodePos to a CodePtr (same fields, different intent).
    pub fn pos_to_ptr(pos: CodePos) -> CodePtr {
        CodePtr {
            arena: pos.arena,
            offset: pos.offset,
        }
    }

    pub fn flush_icache_range(&self, start: CodePos, end: CodePos) {
        if self.arenas.is_empty() {
            return;
        }

        if start.arena == end.arena {
            // Common case: function fits in one arena.
            self.arenas[start.arena].flush_icache_range(start.offset, end.offset - start.offset);
        } else {
            // Spans multiple arenas.
            let first = &self.arenas[start.arena];
            first.flush_icache_range(start.offset, first.len() - start.offset);

            for i in (start.arena + 1)..end.arena {
                let a = &self.arenas[i];
                a.flush_icache_range(0, a.len());
            }

            self.arenas[end.arena].flush_icache_range(0, end.offset);
        }
    }

    /// Total bytes written across all arenas.
    pub fn len(&self) -> usize {
        self.arenas.iter().map(|a| a.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.arenas.is_empty()
    }

    /// Total capacity across all arenas (committed memory).
    pub fn capacity(&self) -> usize {
        self.arenas.iter().map(|a| a.capacity()).sum()
    }

    pub fn remaining(&self) -> usize {
        self.arenas.iter().map(|a| a.remaining()).sum()
    }

    pub fn arena_count(&self) -> usize {
        self.arenas.len()
    }

    pub fn arena_size(&self) -> usize {
        self.arena_size
    }

    fn push_arena(&mut self) -> Result<(), VecError> {
        let arena = DualMappedArena::new(self.arena_size)?;
        self.arenas.push(arena);
        Ok(())
    }
}

impl Default for DualMappedVec {
    fn default() -> Self {
        Self::new(MAP_DEFAULT_SIZE)
    }
}

/// Stable pointer into the code heap — arena index + byte offset.
/// Arena memory never moves so this is valid for the heap's lifetime.
#[derive(Debug, Clone, Copy)]
pub struct CodePtr {
    pub arena: usize,
    pub offset: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct CodePos {
    pub arena: usize,
    pub offset: usize,
}

impl From<CodePtr> for CodePos {
    fn from(value: CodePtr) -> Self {
        Self {
            arena: value.arena,
            offset: value.offset,
        }
    }
}

impl From<CodePos> for CodePtr {
    fn from(value: CodePos) -> Self {
        Self {
            arena: value.arena,
            offset: value.offset,
        }
    }
}

#[derive(Debug)]
pub enum VecError {
    /// Arena is full and a new one could not be allocated.
    Alloc(std::io::Error),
    /// A single write is larger than the configured arena size.
    WriteTooLarge { write: usize, arena_size: usize },
}

impl std::fmt::Display for VecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VecError::Alloc(e) => write!(f, "arena alloc failed: {e}"),
            VecError::WriteTooLarge { write, arena_size } => {
                write!(f, "write {write}b exceeds arena size {arena_size}b")
            }
        }
    }
}
impl std::error::Error for VecError {}
impl From<std::io::Error> for VecError {
    fn from(e: std::io::Error) -> Self {
        VecError::Alloc(e)
    }
}
