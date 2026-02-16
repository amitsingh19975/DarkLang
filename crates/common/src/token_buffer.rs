use std::{
    fmt::{Debug, Display},
    sync::{Arc, Mutex},
};

use bumpalo::Bump;
use smallvec::SmallVec;

use crate::{
    index::{Index, IndexType},
    source_manager::SourceManager,
    value_store::{IdentifierId, IntId, RealId, SharedValueStores, StringId, StringLiteralId},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TokenIndex(IndexType);

impl Index for TokenIndex {
    fn value(&self) -> IndexType {
        self.0
    }

    fn from_raw(value: IndexType) -> Self {
        Self::new(value)
    }
}

impl TokenIndex {
    pub const INVALID: TokenIndex = TokenIndex::new(-1);
    pub const NON_FIRST_COMMENT_TOKEN: TokenIndex = TokenIndex::new(1);

    pub const fn new(id: IndexType) -> Self {
        Self(id)
    }
}

impl Display for TokenIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_valid() {
            write!(f, "token({})", self.value())
        } else {
            write!(f, "token(<invalid>)")
        }
    }
}

impl Default for TokenIndex {
    fn default() -> Self {
        Self::INVALID
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LineIndex(IndexType);

impl Index for LineIndex {
    fn value(&self) -> IndexType {
        self.0
    }

    fn from_raw(value: IndexType) -> Self {
        Self::new(value)
    }
}

impl LineIndex {
    pub const INVALID: LineIndex = LineIndex::new(-1);

    pub const fn new(id: IndexType) -> Self {
        Self(id)
    }
}

impl Display for LineIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_valid() {
            write!(f, "line({})", self.value())
        } else {
            write!(f, "line(<invalid>)")
        }
    }
}

impl Default for LineIndex {
    fn default() -> Self {
        Self::INVALID
    }
}

#[derive(Clone, Copy)]
pub union TokenInfoIndex {
    id: IdentifierId,
    string_literal: StringLiteralId,
    integer: IntId,
    reals: RealId,
    open_paren: TokenIndex,
    close_paren: TokenIndex,
    error_length: i32,
}

impl PartialEq for TokenInfoIndex {
    fn eq(&self, other: &Self) -> bool {
        unsafe {
            // All fields are 4 bytes, just compare as u32
            std::mem::transmute::<_, u32>(*self) == std::mem::transmute::<_, u32>(*other)
        }
    }
}

impl Eq for TokenInfoIndex {}

use std::hash::{Hash, Hasher};

impl Hash for TokenInfoIndex {
    fn hash<H: Hasher>(&self, state: &mut H) {
        unsafe {
            let raw: u32 = std::mem::transmute(*self);
            raw.hash(state);
        }
    }
}

impl std::fmt::Debug for TokenInfoIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        unsafe {
            f.debug_struct("TokenInfoIndex")
                .field("id", &self.id)
                .field("string_literal", &self.string_literal)
                .field("integer", &self.integer)
                .field("reals", &self.reals)
                .field("open_paren", &self.open_paren)
                .field("close_paren", &self.close_paren)
                .field("error_length", &self.error_length)
                .finish()
        }
    }
}

pub trait TokenKind: Display {
    fn is_opening_symbol(&self) -> bool;
    fn is_closing_symbol(&self) -> bool;
    fn fixed_spelling(&self) -> &'static str;
    fn is_error(&self) -> bool;
    fn is_real_literal(&self) -> bool;
    fn is_integer_literal(&self) -> bool;
    fn is_string_literal(&self) -> bool;
    fn is_file_start(&self) -> bool;
    fn is_file_end(&self) -> bool;
    fn is_identifier(&self) -> bool;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenInfo<K> {
    pub kind: K,
    pub has_trailing_space: bool,
    pub is_recovery: bool,
    pub line: LineIndex,
    pub offset: u32,
    pub index: TokenInfoIndex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LineInfo {
    pub start: u32,
    pub len: u32,
    pub indent: u32,
}

impl LineInfo {
    pub fn new(start: u32, len: u32, indent: u32) -> Self {
        Self { start, len, indent }
    }

    pub fn from_start(start: u32) -> Self {
        Self::new(start, u32::MAX, 0)
    }
}

struct PrintWidths {
    index: u32,
    kind: u32,
    line: u32,
    column: u32,
    indent: u32,
}

impl PrintWidths {
    fn widen(&mut self, other: &Self) {
        self.index = other.index.max(self.index);
        self.kind = other.kind.max(self.kind);
        self.line = other.line.max(self.line);
        self.column = other.column.max(self.column);
        self.indent = other.indent.max(self.indent);
    }
}

#[derive(Debug)]
pub struct TokenizedBuffer<'a, K> {
    allocator: Bump,
    value_store: Arc<Mutex<SharedValueStores>>,
    source: &'a SourceManager,
    computed_strings: SmallVec<[Box<str>; 8]>,
    token_infos: SmallVec<[TokenInfo<K>; 8]>,
    line_infos: SmallVec<[LineInfo; 8]>,
    expected_parse_tree_size: i32,
    has_errors: bool,
}

impl<'a, K: Copy + TokenKind> TokenizedBuffer<'a, K> {
    pub fn get_kind(&self, index: TokenIndex) -> K {
        self.get_token_info(index).kind
    }

    pub fn get_line(&self, index: TokenIndex) -> LineIndex {
        self.get_token_info(index).line
    }

    pub fn get_line_number_from_token_index(&self, index: TokenIndex) -> u32 {
        self.get_line_number_from_line_index(self.get_line(index))
    }

    pub fn get_line_number_from_line_index(&self, index: LineIndex) -> u32 {
        assert!(index.is_valid());
        index.as_unsigned()
    }

    pub fn get_column_number(&self, index: TokenIndex) -> u32 {
        let line_offset = self.get_line_offset(self.get_line(index));
        let token_offset = self.get_token_offset(index);
        token_offset - line_offset + 1
    }

    pub fn get_token_offset(&self, index: TokenIndex) -> u32 {
        self.get_token_info(index).offset
    }

    pub fn get_line_offset(&self, index: LineIndex) -> u32 {
        self.get_line_info(index).start
    }

    pub fn get_indent_column_number(&self, index: LineIndex) -> u32 {
        self.get_line_info(index).indent + 1
    }

    pub fn get_identifier(&self, index: TokenIndex) -> IdentifierId {
        unsafe { self.get_token_info(index).index.id }
    }

    pub fn get_int_literal(&self, index: TokenIndex) -> IntId {
        unsafe { self.get_token_info(index).index.integer }
    }

    pub fn get_real_literal(&self, index: TokenIndex) -> RealId {
        unsafe { self.get_token_info(index).index.reals }
    }

    pub fn get_string_literal(&self, index: TokenIndex) -> StringLiteralId {
        unsafe { self.get_token_info(index).index.string_literal }
    }

    pub fn get_type_literal_size(&self, index: TokenIndex) -> IntId {
        unsafe { self.get_token_info(index).index.integer }
    }

    pub fn get_matched_closing_token(&self, index: TokenIndex) -> TokenIndex {
        let info = self.get_token_info(index);
        assert!(
            info.kind.is_opening_symbol(),
            "Token is not an opening token!"
        );
        unsafe { self.get_token_info(index).index.close_paren }
    }

    pub fn get_matched_opening_token(&self, index: TokenIndex) -> TokenIndex {
        let info = self.get_token_info(index);
        assert!(
            info.kind.is_closing_symbol(),
            "Token is not an closing token!"
        );
        unsafe { self.get_token_info(index).index.open_paren }
    }

    pub fn has_leading_whitespace(&self, index: TokenIndex) -> bool {
        Some(index) == self.tokens().next()
            || self
                .get_token_info(TokenIndex::new(index.value() - 1))
                .has_trailing_space
    }

    pub fn has_trailing_space(&self, index: TokenIndex) -> bool {
        self.get_token_info(index).has_trailing_space
    }

    pub fn get_end_loc(&self, index: TokenIndex) -> (LineIndex, u32) {
        let mut line = self.get_line(index);
        let mut offset = self.get_token_offset(index);
        let text = self.get_token_text(index);

        if let Some((first, last)) = text.rsplit_once('\n') {
            if last.is_empty() {
                // Text ends with '\n' - we're at the start of a new line
                line = LineIndex::new(line.value() + (first.matches('\n').count() as i32) + 1);
                offset += text.len() as u32; // Points past the final '\n'
            } else {
                // Text has content after the last '\n'
                line = LineIndex::new(line.value() + (first.matches('\n').count() as i32) + 1);
                offset += (first.len() + 1) as u32; // Points to start of last line
            }
        } else {
            // No newline - stays on same line
            // offset unchanged (or += text.len() if tracking end position)
        }

        (line, offset)
    }

    pub fn get_next_line(&self, index: LineIndex) -> LineIndex {
        let idx = index.value();
        assert!(
            (index.as_unsigned() as usize) < self.line_infos.len(),
            "Line overflow"
        );
        LineIndex::new(idx + 1)
    }

    pub fn get_prev_line(&self, index: LineIndex) -> LineIndex {
        let idx = index.value();
        assert!((index.as_unsigned() as usize) > 0, "Line underflow");
        LineIndex::new(idx - 1)
    }

    pub fn has_error(&self) -> bool {
        self.has_errors
    }

    pub fn size(&self) -> usize {
        self.token_infos.len()
    }

    pub fn token_infos(&self) -> i32 {
        self.expected_parse_tree_size
    }

    pub fn source(&self) -> &SourceManager {
        self.source
    }

    pub fn get_token_text(&self, index: TokenIndex) -> &str {
        let info = self.get_token_info(index);
        let spelling = info.kind.fixed_spelling();

        if !spelling.is_empty() {
            return spelling;
        };

        if info.kind.is_error() {
            return self
                .source
                .text_at(info.offset as usize, unsafe {
                    info.index.error_length as usize
                })
                .expect("offset should be valid");
        }

        if info.kind.is_integer_literal() || info.kind.is_real_literal() {
            todo!("Add number literal lexing");
        }

        if info.kind.is_string_literal() {
            todo!("Add string literal lexing")
        }

        if info.kind.is_file_start() || info.kind.is_file_end() {
            return "";
        }

        assert!(
            info.kind.is_identifier(),
            "Expected identifier got '{}'",
            info.kind
        );

        self.value_store
            .lock()
            .expect("Locking should not fail")
            .identifiers()
            .get(self.get_identifier(index))
    }

    fn get_token_info(&self, index: TokenIndex) -> &TokenInfo<K> {
        assert!(index.is_valid());
        &self.token_infos[index.value() as usize]
    }

    fn get_token_info_mut(&mut self, index: TokenIndex) -> &mut TokenInfo<K> {
        assert!(index.is_valid());
        &mut self.token_infos[index.value() as usize]
    }

    fn get_line_info(&self, index: LineIndex) -> &LineInfo {
        assert!(index.is_valid());
        &self.line_infos[index.value() as usize]
    }

    fn get_line_info_mut(&mut self, index: LineIndex) -> &mut LineInfo {
        assert!(index.is_valid());
        &mut self.line_infos[index.value() as usize]
    }

    fn tokens(&self) -> impl Iterator<Item = TokenIndex> {
        (0..self.token_infos.len()).map(|i| TokenIndex::new(i as i32))
    }
}
