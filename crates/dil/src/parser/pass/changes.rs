use bitflags::bitflags;

use crate::parser::ir::ids::OpId;

bitflags! {
    /// The kinds of fact an analysis can depend on.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ChangeSet: u8 {
        /// Ops, regions or blocks added, removed or moved.
        const STRUCTURE = 1 << 0;
        /// Terminators or successors changed.
        const CFG       = 1 << 1;
        /// Operands, results or block arguments changed (the use-def graph).
        const SSA       = 1 << 2;
        /// A value or attribute type changed.
        const TYPES     = 1 << 3;
        /// A symbol was defined, renamed, removed or a symbol reference changed.
        const SYMBOLS   = 1 << 4;
        /// An op's effect flags or attributes that decide effects changed.
        const EFFECTS   = 1 << 5;
    }
}

/// One edit: what kind, and the op whose subtree it touched.
#[derive(Debug, Clone, Copy)]
pub struct MutationEvent {
    pub changes: ChangeSet,
    /// op whose subtree changed.
    pub op: OpId,
}
