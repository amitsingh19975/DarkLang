use std::{
    cell::OnceCell,
    fs::File,
    ops::Deref,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use dark_lang_diagnostics::{
    consumer::Consumer, converter::LocationConverter, emitter::Emitter, location::Location,
};
use memmap2::Mmap;
use stable_deref_trait::StableDeref;

#[derive(Debug)]
enum Inner {
    Mapped {
        id: PathBuf,
        data: Mmap,
        is_regular: bool,
    },
    Memory {
        id: String,
        data: Box<[u8]>,
    },
}

#[derive(Debug)]
pub struct SourceManager {
    inner: Inner,
    /// cached line indices for fast lookup using binary search
    newline_cache: OnceCell<Vec<u32>>,
}

impl SourceManager {
    pub fn from_file_raw(path: &Path) -> Result<Self, SourceError> {
        let file = File::open(path)?;
        let is_regular = file.metadata()?.is_file();
        let data = unsafe { Mmap::map(&file)? };
        std::str::from_utf8(&data)?;
        Ok(Self {
            inner: Inner::Mapped {
                id: path.into(),
                data,
                is_regular,
            },
            newline_cache: OnceCell::new(),
        })
    }

    pub fn from_vec_raw(id: impl Into<String>, content: Vec<u8>) -> Result<Self, SourceError> {
        std::str::from_utf8(&content)?;
        Ok(Self {
            inner: Inner::Memory {
                id: id.into(),
                data: content.into_boxed_slice(),
            },
            newline_cache: OnceCell::new(),
        })
    }

    pub fn from_vec(
        id: impl Into<String>,
        content: Vec<u8>,
        consumer: Arc<Mutex<dyn Consumer>>,
    ) -> Option<Self> {
        let converter = FilenameConverter;
        let emitter = Emitter::new(&consumer, &converter);
        let tmp: String = id.into();
        match Self::from_vec_raw(&tmp, content) {
            Ok(s) => Some(s),
            Err(e) => {
                emitter
                    .error(tmp, format!("Error opening file for read: {e}"))
                    .emit()
                    .expect("Unable to emit error");
                None
            }
        }
    }

    pub fn from_file(path: &Path, consumer: Arc<Mutex<dyn Consumer>>) -> Option<Self> {
        let converter = FilenameConverter;
        let emitter = Emitter::new(&consumer, &converter);

        match Self::from_file_raw(path) {
            Ok(s) => Some(s),
            Err(e) => {
                let filename = path.to_str().unwrap_or("<?>").to_string();
                emitter
                    .error(filename, format!("Error opening file for read: {e}"))
                    .emit()
                    .expect("Unable to emit error");
                None
            }
        }
    }

    pub fn from_string(id: impl Into<String>, content: String) -> Self {
        Self {
            inner: Inner::Memory {
                id: id.into(),
                data: content.into_bytes().into_boxed_slice(),
            },
            newline_cache: OnceCell::new(),
        }
    }

    pub fn source(&self) -> &str {
        unsafe { std::str::from_utf8_unchecked(self.as_bytes()) }
    }

    pub fn id(&self) -> &str {
        match &self.inner {
            Inner::Mapped { id, .. } => id.to_str().unwrap_or("<invalid path>"),
            Inner::Memory { id, .. } => id,
        }
    }

    pub fn is_regular(&self) -> bool {
        match &self.inner {
            Inner::Mapped { is_regular, .. } => *is_regular,
            _ => false,
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        match &self.inner {
            Inner::Mapped { data, .. } => data,
            Inner::Memory { data, .. } => data,
        }
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.as_bytes().as_ptr()
    }

    pub fn len(&self) -> usize {
        self.as_bytes().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Build line index cache (called lazily on first use)
    fn build_line_index(&self) -> Vec<u32> {
        let mut lines = vec![0]; // Line 0 starts at byte 0

        for (idx, &byte) in self.as_bytes().iter().enumerate() {
            if byte == b'\n' {
                // Next line starts after the newline
                lines.push((idx + 1) as u32);
            }
        }

        lines
    }

    /// Get the line index cache, building it if necessary
    fn line_starts(&self) -> &[u32] {
        self.newline_cache.get_or_init(|| self.build_line_index())
    }

    /// Get total number of lines
    pub fn line_count(&self) -> usize {
        self.line_starts().len()
    }

    /// Find the line number containing a byte offset (0-indexed)
    /// Uses binary search - O(log n) instead of O(n)
    pub fn line_index(&self, byte_offset: usize) -> Option<usize> {
        if byte_offset > self.len() {
            return None;
        }

        let starts = self.line_starts();
        let offset = byte_offset as u32;

        // Binary search for the line containing this offset
        match starts.binary_search(&offset) {
            // Exact match - offset is at the start of a line
            Ok(line) => Some(line),
            // Offset is between line starts
            Err(next_line) => Some(next_line.saturating_sub(1)),
        }
    }

    // Get line and column from byte offset (both 0-indexed)
    /// Uses binary search - O(log n) instead of O(n)
    pub fn line_col(&self, byte_offset: usize) -> Option<(usize, usize)> {
        if byte_offset > self.len() {
            return None;
        }

        let line = self.line_index(byte_offset)?;
        let starts = self.line_starts();
        let line_start = starts[line] as usize;

        // Column is the offset from the start of the line
        let col = byte_offset - line_start;

        Some((line, col))
    }

    /// Get the byte range for a specific line (0-indexed)
    /// O(1) lookup using cached line starts
    pub fn line_span(&self, line_num: usize) -> Option<(usize, usize)> {
        let starts = self.line_starts();

        if line_num >= starts.len() {
            return None;
        }

        let start = starts[line_num] as usize;
        let end = if line_num + 1 < starts.len() {
            // Not the last line - end before the next line's start (excluding \n)
            (starts[line_num + 1] as usize).saturating_sub(1)
        } else {
            // Last line - end at EOF
            self.len()
        };

        Some((start, end))
    }

    /// Get a specific line's content (0-indexed)
    pub fn line(&self, line_num: usize) -> Option<&str> {
        let (start, end) = self.line_span(line_num)?;
        self.slice(start, end)
    }

    /// Get a slice of the source by byte range
    pub fn slice(&self, start: usize, end: usize) -> Option<&str> {
        self.source().get(start..end)
    }

    /// Get text from a byte offset with length
    pub fn text_at(&self, offset: usize, len: usize) -> Option<&str> {
        self.slice(offset, offset + len)
    }

    /// Check if a byte offset is a character boundary
    pub fn is_char_boundary(&self, offset: usize) -> bool {
        self.source().is_char_boundary(offset)
    }
}

impl Deref for SourceManager {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl AsRef<str> for SourceManager {
    fn as_ref(&self) -> &str {
        self.source()
    }
}

impl AsRef<[u8]> for SourceManager {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

// Optional: Implement PartialEq manually if needed
impl PartialEq for SourceManager {
    fn eq(&self, other: &Self) -> bool {
        // Compare by content, not the backing storage type
        self.id() == other.id() && self.as_bytes() == other.as_bytes()
    }
}

impl Eq for SourceManager {}

// SAFETY: Both Mmap and Box<[u8]> are StableDeref.
// Moving SourceManager doesn't move the underlying data.
unsafe impl StableDeref for SourceManager {}

#[derive(Debug)]
pub enum SourceError {
    Io(std::io::Error),
    InvalidUtf8(std::str::Utf8Error),
}

impl std::fmt::Display for SourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {}", e),
            Self::InvalidUtf8(e) => write!(f, "Invalid UTF-8: {}", e),
        }
    }
}

impl std::error::Error for SourceError {}

impl From<std::io::Error> for SourceError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<std::str::Utf8Error> for SourceError {
    fn from(e: std::str::Utf8Error) -> Self {
        Self::InvalidUtf8(e)
    }
}

struct FilenameConverter;

impl LocationConverter for FilenameConverter {
    type LocT = String;

    fn convert(
        &self,
        loc: Self::LocT,
        builder: &mut dark_lang_diagnostics::basic::DiagnosticBuilder<Self::LocT>,
    ) -> Option<dark_lang_diagnostics::span::Span /*marker*/> {
        builder.add_line(Location::builder(loc, 0, 0).build());
        None
    }
}
