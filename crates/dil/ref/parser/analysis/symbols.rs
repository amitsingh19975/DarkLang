//! Symbol tables as an analysis, wrapping `ir::symbols::SymbolTables`.

use crate::parser::{
    analysis::{Analysis, AnalysisCx},
    ir::{ids::OpId, symbols::SymbolTables},
    pass::{ChangeSet, PassResult},
};

/// Definitions and resolved uses of the symbols under a table op. The builder and the converter
/// already produce `SymbolDef`s and `SymbolUse`s while they work; a pass that edits symbols
/// either edits through `Editor` (which logs `SYMBOLS`) or the table is rebuilt.
pub struct SymbolTableInfo {
    pub tables: SymbolTables,
}

impl Analysis for SymbolTableInfo {
    const INVALIDATED_BY: ChangeSet = ChangeSet::SYMBOLS.union(ChangeSet::STRUCTURE);

    fn name() -> &'static str {
        "symbol-tables"
    }

    fn compute(_cx: &mut AnalysisCx<'_>, _op: OpId) -> PassResult<Self> {
        todo!("collect defs (ops with OpFlags::SYMBOL) and uses (symbol-ref attributes), SymbolTables::build + resolve_all")
    }
}
