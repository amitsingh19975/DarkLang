//! The front-end facade: the `Instrument` the CLI and `lex` / `parse_module` already use.

use std::time::Duration;

/// One measured phase, kept for the table `--trace` prints.
pub struct PhaseTrace {
    pub name: &'static str,
    pub duration: Duration,
    pub counters: Vec<(&'static str, u64)>,
}

/// Same API as today's `src/instrument.rs` (`new`, `disabled`, `is_enabled`, `phase`, `phases`,
/// `report`), implemented on an [`InstrumentManager`](super::InstrumentManager) with a
/// [`TimingHook`](super::TimingHook), so the front end and the passes land in one table.
///
/// Migration: move today's file here unchanged, then change `phase` to forward to the manager.
/// The table renderer (box drawing) moves into `timing.rs` and is shared.
pub struct Instrument {
    // enabled: bool, manager: InstrumentManager, phases: Vec<PhaseTrace>
}

impl Instrument {
    pub fn new(_enabled: bool) -> Self {
        todo!()
    }

    pub fn disabled() -> Self {
        Self::new(false)
    }

    pub fn is_enabled(&self) -> bool {
        todo!()
    }

    pub fn phase<T>(
        &mut self,
        _name: &'static str,
        _body: impl FnOnce() -> T,
        _count: impl FnOnce(&T) -> Vec<(&'static str, u64)>,
    ) -> T {
        todo!("forward to manager.phase and push a PhaseTrace")
    }

    pub fn phases(&self) -> &[PhaseTrace] {
        todo!()
    }

    pub fn report(&self) {
        todo!()
    }
}
