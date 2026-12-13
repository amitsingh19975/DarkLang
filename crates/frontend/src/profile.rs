//! Lightweight, zero-overhead-when-disabled frontend & driver phase instrumentation,
//! built on `dark_lang_dil::instrument::TimingHook` so frontend, driver, and IR passes share
//! the exact same `Timing` table format (`Name | Wall | CPU | Runs`).
//!
//! Enable via `DARK_TIMING=1` or `--timing` (`profile::enable()`), then call `profile::finish()`
//! at the end of a compilation command to print the table to stderr.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use dark_lang_dil::instrument::{Instrumentation, PhaseEvent, TimingHook};

static ENABLED: AtomicBool = AtomicBool::new(false);
static ENV_CHECKED: OnceLock<bool> = OnceLock::new();
static HOOK: OnceLock<TimingHook> = OnceLock::new();

#[inline]
pub fn is_enabled() -> bool {
    if ENABLED.load(Ordering::Relaxed) {
        return true;
    }
    *ENV_CHECKED.get_or_init(|| std::env::var_os("DARK_TIMING").is_some())
}

/// Explicitly enables frontend/driver phase timing (e.g. from `--timing`).
pub fn enable() {
    ENABLED.store(true, Ordering::Relaxed);
}

#[inline]
fn hook() -> &'static TimingHook {
    HOOK.get_or_init(TimingHook::new)
}

/// Records a completed phase event with optional counters.
#[inline]
pub fn record(name: &'static str, duration: Duration, counters: Vec<(&'static str, u64)>) {
    if !is_enabled() {
        return;
    }
    hook().phase(&PhaseEvent {
        name,
        duration,
        counters,
    });
}

/// Measures `body` under phase `name` when timing is enabled; zero overhead when disabled.
#[inline]
pub fn span<T>(name: &'static str, body: impl FnOnce() -> T) -> T {
    if !is_enabled() {
        return body();
    }
    let start = Instant::now();
    let out = body();
    record(name, start.elapsed(), Vec::new());
    out
}

/// Measures `body` under phase `name` and attaches counters extracted from the result.
#[inline]
pub fn span_with<T>(
    name: &'static str,
    body: impl FnOnce() -> T,
    count: impl FnOnce(&T) -> Vec<(&'static str, u64)>,
) -> T {
    if !is_enabled() {
        return body();
    }
    let start = Instant::now();
    let out = body();
    let counters = count(&out);
    record(name, start.elapsed(), counters);
    out
}

/// Emits the rendered `Timing` table to stderr if timing is enabled and any phases were recorded.
pub fn finish() {
    if !is_enabled() {
        return;
    }
    if let Some(h) = HOOK.get() {
        h.finish();
    }
}
