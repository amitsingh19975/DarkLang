//! Instrumentation: watching the front end and the pass pipeline without the code being watched
//! knowing who is watching.
//!
//! Target path: `crates/dil/src/instrument/` — replaces the single file `src/instrument.rs`.
//! `lib.rs` already has `pub mod instrument;`, so only the file becomes a directory.
//!
//! One [`InstrumentManager`] is shared by everything: the front end reports *phases* (lex, cst,
//! convert), the pass manager reports *pipelines*, *passes* and *analyses*. Hooks implement
//! [`Instrumentation`] and override only what they care about. With no hooks the manager is one
//! `is_empty()` check per event, so a normal build pays nothing.
//!
//! Hooks take `&self` and are `Sync`: read-only passes run on several threads and report from
//! all of them. A hook that keeps state uses atomics or a lock of its own.
//!
//! The old `Instrument` (`--trace`) stays as a thin facade in [`phases`], so the CLI and the
//! three call sites in `lex` / `parse_module` do not change.

mod hooks;
mod ir_print;
mod manager;
mod phases;
mod statistics;
mod timing;
mod trace;
mod verify_each;

pub use hooks::{
    AnalysisEvent, Instrumentation, PassEvent, PassStatus, PhaseEvent, PipelineEvent, Verdict,
};
pub use ir_print::{IrPrintHook, PrintFilter};
pub use manager::InstrumentManager;
pub use phases::{Instrument, PhaseTrace};
pub use statistics::StatisticsHook;
pub use timing::TimingHook;
pub use trace::ChromeTraceHook;
pub use verify_each::VerifyEachHook;
