use dark_lang_common::{
    define_index,
    index::Index,
    lexer::token_buffer::TokenIndex,
    value_store::{IdentifierId, StringLiteralId},
};

define_index!(LocId {});
define_index!(CaptureTableId {});

/// The named spans of one source expression (`~write42 = [ array = loc(…), index = loc(…) ]`): what a panic or a failed check can point at and name. Each
/// entry is a location, so a table is the same for a front end's tokens (`Loc::Source`) and for text (`Loc::FileRange`).
#[derive(Debug, Clone)]
pub struct CaptureTable {
    pub name: IdentifierId,
    pub entries: Vec<(IdentifierId, LocId)>,
}

impl CaptureTable {
    /// The location captured under `name`.
    pub fn get(&self, name: IdentifierId) -> Option<LocId> {
        self.entries
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, l)| *l)
    }
}

#[derive(Debug)]
pub enum Loc {
    // `loc(filename = "file.mlir", line, col)`
    File {
        file: StringLiteralId,
        line: u32,
        col: u32,
    },
    /// `loc("file":line:col to line:col)`: a stretch of a text file (1 based, the end exclusive).
    FileRange {
        file: StringLiteralId,
        line: u32,
        col: u32,
        end_line: u32,
        end_col: u32,
    },
    /// `base` and the named spans `table` gives to parts of it (`~name` on an op): the location stays what `base` says, and a report that wants to name a
    /// part of the expression finds it in the table.
    Tagged {
        base: LocId,
        table: CaptureTableId,
    },
    Unknown,
    /// Tokens `first..=last` of a front end's buffer (see [`super::source`]).
    Source {
        source: u32,
        first: u32,
        last: u32,
    },
    // `loc(name = "name")`
    Name(StringLiteralId),
    // `loc(callsize(callee at caller))`
    Callsite {
        callee: LocId,
        caller: LocId,
    },
    /// `loc(fused[loc1, loc2])` or `loc(fused<"meta">[loc1, loc2])`
    Fused {
        locs: Vec<LocId>,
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

    pub fn from_toks(s: TokenIndex, e: TokenIndex) -> Self {
        let e = if e.is_valid() { e } else { s };
        let len = (e.value() - s.value()).max(0) as u32;
        Self(s, len)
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

    pub fn set_start_token(&mut self, s: TokenIndex) {
        self.0 = s;
    }

    pub fn set_end_token(&mut self, e: TokenIndex) {
        if !e.is_valid() {
            self.1 = 0;
            return;
        }

        let len = (e.value() - self.0.value()).max(0) as u32;
        self.1 = len;
    }
}

impl Default for TokenSpan {
    fn default() -> Self {
        Self::INVALID
    }
}

define_index!(TokenSpanIndex {});
