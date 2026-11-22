//! In-memory open document storage, incremental LSP text edits, and fast UTF-8 ↔ UTF-16 position mapping.

use std::sync::Arc;

use dark_lang_adt::map::ConcurrentMap;
use dark_lang_diagnostics::span::Span;
use lsp_types::{Position, Range, TextDocumentContentChangeEvent, Uri};

use crate::analysis::Analysis;

/// Precomputed line table for `O(log N)` byte-offset ↔ LSP UTF-16 `Position` conversion.
#[derive(Debug, Clone)]
pub struct LineIndex {
    /// Byte offset of the start of each line.
    line_starts: Vec<u32>,
    /// True when the entire source is pure ASCII (UTF-8 bytes == UTF-16 code units).
    ascii_only: bool,
}

impl LineIndex {
    pub fn new(text: &str) -> Self {
        let mut line_starts = vec![0u32];
        let mut ascii_only = true;
        for (i, b) in text.bytes().enumerate() {
            if b >= 0x80 {
                ascii_only = false;
            } else if b == b'\n' {
                line_starts.push((i + 1) as u32);
            }
        }
        Self {
            line_starts,
            ascii_only,
        }
    }

    pub fn line_count(&self) -> usize {
        self.line_starts.len()
    }

    /// Converts a UTF-8 byte offset in `text` to an LSP `Position` (0-based line, UTF-16 column).
    pub fn position(&self, text: &str, offset: usize) -> Position {
        let clamped = clamp_char_boundary(text, offset);
        let line = match self.line_starts.binary_search(&(clamped as u32)) {
            Ok(idx) => idx,
            Err(next) => next.saturating_sub(1),
        };
        let line_start = self.line_starts[line] as usize;
        let col = if self.ascii_only {
            (clamped - line_start) as u32
        } else {
            text[line_start..clamped]
                .chars()
                .map(|c| c.len_utf16() as u32)
                .sum()
        };
        Position::new(line as u32, col)
    }

    /// Converts a byte `Span` into an LSP `Range`.
    pub fn range(&self, text: &str, span: Span) -> Range {
        let start = span.start().min(text.len());
        let end = span.end().clamp(start, text.len());
        Range::new(self.position(text, start), self.position(text, end))
    }

    /// Converts an LSP `Position` (0-based line, UTF-16 column) into a UTF-8 byte offset.
    pub fn offset(&self, text: &str, pos: Position) -> usize {
        let line = pos.line as usize;
        if line >= self.line_starts.len() {
            return text.len();
        }
        let line_start = self.line_starts[line] as usize;
        let line_end = self
            .line_starts
            .get(line + 1)
            .map(|&s| s as usize)
            .unwrap_or(text.len());
        let slice = text[line_start..line_end].trim_end_matches(['\r', '\n']);

        if self.ascii_only {
            return line_start + (pos.character as usize).min(slice.len());
        }

        let mut utf16_col = 0u32;
        for (byte_idx, ch) in slice.char_indices() {
            if utf16_col >= pos.character {
                return line_start + byte_idx;
            }
            utf16_col += ch.len_utf16() as u32;
        }
        line_start + slice.len()
    }

    /// Returns the byte slice of 0-based `line` (without trailing `\r\n`).
    pub fn line_text<'a>(&self, text: &'a str, line: usize) -> &'a str {
        let Some(&start) = self.line_starts.get(line) else {
            return "";
        };
        let end = self
            .line_starts
            .get(line + 1)
            .map(|&s| s as usize)
            .unwrap_or(text.len());
        text[start as usize..end].trim_end_matches(['\r', '\n'])
    }
}

fn clamp_char_boundary(text: &str, offset: usize) -> usize {
    let mut i = offset.min(text.len());
    while i > 0 && !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Applies full or incremental LSP `didChange` edits to `text`.
pub fn apply_content_changes(text: &mut String, changes: &[TextDocumentContentChangeEvent]) {
    for change in changes {
        match change.range {
            None => {
                text.clear();
                text.push_str(&change.text);
            }
            Some(range) => {
                let index = LineIndex::new(text);
                let start = index.offset(text, range.start);
                let end = index.offset(text, range.end).max(start);
                text.replace_range(start..end, &change.text);
            }
        }
    }
}

/// Live state of an open document in the editor.
pub struct DocumentState {
    pub uri: Uri,
    pub version: i32,
    pub text: String,
    pub analysis: Arc<Analysis>,
}

/// Thread-safe store of currently open documents backed by `dark_lang_adt::map::ConcurrentMap`.
#[derive(Default)]
pub struct DocumentStore {
    docs: ConcurrentMap<Uri, Arc<DocumentState>>,
}

impl DocumentStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open(&self, uri: Uri, version: i32, text: String, analysis: Arc<Analysis>) {
        self.docs.insert(
            uri.clone(),
            Arc::new(DocumentState {
                uri,
                version,
                text,
                analysis,
            }),
        );
    }

    pub fn apply_changes(
        &self,
        uri: &Uri,
        version: i32,
        changes: &[TextDocumentContentChangeEvent],
    ) -> Option<String> {
        let prev = self.docs.get(uri)?.clone();
        let mut text = prev.text.clone();
        apply_content_changes(&mut text, changes);
        let updated = text.clone();
        self.docs.insert(
            uri.clone(),
            Arc::new(DocumentState {
                uri: uri.clone(),
                version,
                text,
                analysis: prev.analysis.clone(),
            }),
        );
        Some(updated)
    }

    pub fn set_analysis(&self, uri: &Uri, analysis: Arc<Analysis>) {
        if let Some(prev) = self.docs.get(uri).map(|e| e.clone()) {
            self.docs.insert(
                uri.clone(),
                Arc::new(DocumentState {
                    uri: prev.uri.clone(),
                    version: prev.version,
                    text: prev.text.clone(),
                    analysis,
                }),
            );
        }
    }

    pub fn get_analysis(&self, uri: &Uri) -> Option<Arc<Analysis>> {
        self.docs.get(uri).map(|e| e.analysis.clone())
    }

    pub fn get_text(&self, uri: &Uri) -> Option<String> {
        self.docs.get(uri).map(|e| e.text.clone())
    }

    pub fn get_version(&self, uri: &Uri) -> Option<i32> {
        self.docs.get(uri).map(|e| e.version)
    }

    pub fn close(&self, uri: &Uri) -> Option<Arc<DocumentState>> {
        self.docs.remove(uri).map(|(_, v)| v)
    }

    pub fn uris(&self) -> Vec<Uri> {
        self.docs.iter().map(|e| e.key().clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_round_trip() {
        let text = "func.func @f() {\n  %0 = arith.constant 1 : i32\n  func.return\n}\n";
        let idx = LineIndex::new(text);
        let off = text.find("arith.constant").unwrap();
        let pos = idx.position(text, off);
        assert_eq!(pos, Position::new(1, 7));
        assert_eq!(idx.offset(text, pos), off);
    }

    #[test]
    fn unicode_utf16_round_trip() {
        // '😀' is 4 UTF-8 bytes and 2 UTF-16 code units.
        let text = "// 😀 hi\n%x = 1\n";
        let idx = LineIndex::new(text);
        let hi_off = text.find("hi").unwrap();
        let pos = idx.position(text, hi_off);
        // "// " (3) + "😀" (2 UTF-16) + " " (1) = 6
        assert_eq!(pos, Position::new(0, 6));
        assert_eq!(idx.offset(text, pos), hi_off);
    }

    #[test]
    fn incremental_edit_replaces_range() {
        let mut text = "func.func @foo() {}\n".to_owned();
        apply_content_changes(
            &mut text,
            &[TextDocumentContentChangeEvent {
                range: Some(Range::new(Position::new(0, 11), Position::new(0, 14))),
                range_length: None,
                text: "bar_baz".to_owned(),
            }],
        );
        assert_eq!(text, "func.func @bar_baz() {}\n");
    }
}
