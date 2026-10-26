use crate::parser::ir::ids::{OpId, RegionId};

bitflags::bitflags! {
    /// Independent semantic domains used for analysis invalidation.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct ChangeSet: u8 {
        const STRUCTURE = 1 << 0;
        const CFG       = 1 << 1;
        const SSA       = 1 << 2;
        const TYPES     = 1 << 3;
        const SYMBOLS   = 1 << 4;
        const EFFECTS   = 1 << 5;

        const ALL = Self::STRUCTURE.bits()
            | Self::CFG.bits()
            | Self::SSA.bits()
            | Self::TYPES.bits()
            | Self::SYMBOLS.bits()
            | Self::EFFECTS.bits();
    }
}

/// One recorded edit: which domains it dirtied and where.
///
/// Events are small and `Copy` so the pass layer can consume them incrementally
/// without cloning large sets.
#[derive(Debug, Clone, Copy)]
pub struct MutationEvent {
    pub changes: ChangeSet,
    pub op: Option<OpId>,
    pub region: Option<RegionId>,
}

/// Everything the pass layer needs to invalidate analyses after mutations.
///
/// Edits are appended to an ordered `log` rather than merged into a set. The
/// session replays only the events it has not seen yet, so each analysis sync
/// invalidates with the *delta* of changes since the previous sync instead of
/// the cumulative union. `changes` keeps the cumulative union for the pass
/// manager's changed/unchanged status.
#[derive(Debug, Default)]
pub struct MutationSummary {
    changes: ChangeSet,
    log: Vec<MutationEvent>,
    global: bool,
}

impl MutationSummary {
    /// The union of every domain touched so far. Used for pass status.
    pub fn changes(&self) -> ChangeSet {
        self.changes
    }

    /// Whether an untracked whole-module edit forced global invalidation.
    pub fn is_global(&self) -> bool {
        self.global
    }

    /// Number of events recorded so far; doubles as the sync cursor.
    pub fn event_count(&self) -> usize {
        self.log.len()
    }

    /// Events recorded at or after `cursor`, in order.
    pub fn events_from(&self, cursor: usize) -> &[MutationEvent] {
        &self.log[cursor.min(self.log.len())..]
    }

    pub(crate) fn record(
        &mut self,
        changes: ChangeSet,
        op: Option<OpId>,
        region: Option<RegionId>,
    ) {
        self.changes |= changes;
        self.log.push(MutationEvent {
            changes,
            op,
            region,
        });
    }

    pub(crate) fn record_global(&mut self, changes: ChangeSet) {
        self.global = true;
        self.record(changes, None, None);
    }
}

#[cfg(test)]
mod tests {
    use super::{ChangeSet, MutationSummary};

    #[test]
    fn cumulative_changes_union_but_events_stay_per_edit() {
        let mut summary = MutationSummary::default();
        summary.record(ChangeSet::SSA, None, None);
        summary.record(ChangeSet::TYPES, None, None);

        // The pass-status view is the union of every edit.
        assert_eq!(summary.changes(), ChangeSet::SSA | ChangeSet::TYPES);

        // The session view is the *delta* since the last sync cursor: replaying
        // only the second event must not resurrect the first edit's domain.
        assert_eq!(summary.event_count(), 2);
        let delta = summary
            .events_from(1)
            .iter()
            .fold(ChangeSet::empty(), |acc, event| acc | event.changes);
        assert_eq!(delta, ChangeSet::TYPES);
    }

    #[test]
    fn events_from_saturates_past_the_end() {
        let mut summary = MutationSummary::default();
        summary.record(ChangeSet::CFG, None, None);
        assert!(summary.events_from(99).is_empty());
    }
}
