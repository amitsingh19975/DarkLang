use dark_lang_common::{
    define_index,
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

pub use dark_lang_common::cst::TokenSpan;

define_index!(TokenSpanIndex {});
