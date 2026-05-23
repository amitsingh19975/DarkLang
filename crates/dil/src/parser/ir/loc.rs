use dark_lang_common::value_store::StringLiteralId;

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
