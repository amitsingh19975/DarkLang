use std::{
    fs::File,
    ops::Deref,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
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
    content_hash: OnceLock<u64>,
}

/// Fast deterministic 64-bit word-at-a-time hash of source bytes (computed lazily once per `SourceManager`).
#[inline]
fn hash_bytes_64(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h: u64 = (bytes.len() as u64).wrapping_mul(K) ^ 0x9e37_79b9_7f4a_7c15;
    let chunks = bytes.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        let w = u64::from_le_bytes(tail);
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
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
            content_hash: OnceLock::new(),
        })
    }

    pub fn from_vec_raw(id: impl Into<String>, content: Vec<u8>) -> Result<Self, SourceError> {
        std::str::from_utf8(&content)?;
        Ok(Self {
            inner: Inner::Memory {
                id: id.into(),
                data: content.into_boxed_slice(),
            },
            content_hash: OnceLock::new(),
        })
    }

    pub fn from_vec(
        id: impl Into<String>,
        content: Vec<u8>,
        consumer: Arc<dyn Consumer>,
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

    pub fn from_file(path: &Path, consumer: Arc<dyn Consumer>) -> Option<Self> {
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
            content_hash: OnceLock::new(),
        }
    }

    /// Cached 64-bit content hash of this source buffer (O(1) after first call).
    #[inline]
    pub fn content_hash(&self) -> u64 {
        *self.content_hash.get_or_init(|| hash_bytes_64(self.as_bytes()))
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

    pub fn as_str(&self) -> &str {
        self.as_ref()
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
        context: &mut dyn dark_lang_diagnostics::basic::DiagnosticBuilderContext,
    ) -> Option<dark_lang_diagnostics::span::Span /*marker*/> {
        context.add_line(Location::builder(loc, 0, 0).build());
        None
    }
}
