use dark_lang_common::{
    define_index, index::Index, lexer::token_buffer::TokenIndex, value_store::StringLiteralId,
};

/// A source location, matching the MLIR location hierarchy.
#[derive(Debug, Clone)]
pub enum IrLoc {
    /// `loc("file.mlir":line:col)`
    File {
        file: StringLiteralId,
        line: u32,
        col: u32,
    },
    /// `loc(unknown)`
    Unknown,
    /// `loc("name")`
    Name(StringLiteralId),
    /// `loc(callsite(callee at caller))`
    Callsite {
        callee: Box<IrLoc>,
        caller: Box<IrLoc>,
    },
    /// `loc(fused[loc1, loc2])` or `loc(fused<"meta">[loc1, loc2])`
    Fused {
        locs: Vec<IrLoc>,
        metadata: Option<StringLiteralId>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenSpan(TokenIndex, u32);

impl TokenSpan {
    pub const INVALID: TokenSpan = TokenSpan::new(TokenIndex::INVALID, 0);

    pub const fn new(t: TokenIndex, len: usize) -> Self {
        Self(t, len as u32)
    }

    pub fn start_index(&self) -> TokenIndex {
        self.0
    }

    pub fn end_index(&self) -> TokenIndex {
        TokenIndex::new(self.start_index().value() + self.len() as i32)
    }

    pub fn len(&self) -> usize {
        self.1 as usize
    }

    pub fn is_empty(&self) -> bool {
        self.1 == 0 || !self.is_valid()
    }

    pub fn is_valid(&self) -> bool {
        self.0.is_valid()
    }
}

impl Default for TokenSpan {
    fn default() -> Self {
        Self::new(TokenIndex::INVALID, 0)
    }
}

define_index!(TokenSpanIndex {});
