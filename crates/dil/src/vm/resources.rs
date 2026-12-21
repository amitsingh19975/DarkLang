//! Cross-platform OS / C resource tracking for `@resource(...)` `@extern` functions in the DIL VM.
//!
//! Functions marked with `@resource(release = "close")` (or `invalid = -1`, `args = [.ret, 1]`) record
//! valid handles here when called; functions marked with `@resource(releases = 0)` untrack the handle
//! when released normally. Any handle still live when a call panics can be reclaimed in LIFO order via
//! [`Vm::reclaim`] / [`Vm::reclaim_since`], and any handle still live when the VM drops is reported.

use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use crate::vm::{Value, ffi};

/// Resource lifecycle metadata attached to an `@extern` declaration via `@resource(...)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResourceSpec {
    /// Acquires a resource handle (in the return value) that must be released by `release`.
    Acquire {
        /// C symbol name of the release function (e.g. `"close"`, `"CloseHandle"`, `"munmap"`).
        release: String,
        /// Dynamic library name of the acquirer (used as fallback if `release` is not declared in the module).
        lib: String,
        /// Human-readable name of the acquiring function (for leak reports).
        label: String,
        /// Explicit sentinel value indicating acquisition failure (e.g. `-1` for `MAP_FAILED` / `INVALID_HANDLE_VALUE`).
        /// When `None`: signed ints treat `< 0` as invalid, pointers/unsigned ints treat `0` as invalid.
        invalid: Option<i64>,
        /// Which values to pass to `release`: `None` = return value, `Some(i)` = caller argument `i`.
        /// Defaults to `[None]` (1-arg `release(ret)`).
        arg_indices: Vec<Option<usize>>,
    },
    /// Releases a previously acquired resource handle passed in argument `arg_index`.
    Release { arg_index: usize },
}

/// Public snapshot of an unclosed `@resource` handle (for leak reports and tests).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveResourceInfo {
    pub label: String,
    pub release: String,
    pub handle: i64,
}

/// One live tracked resource handle awaiting release or reclamation.
pub(crate) struct LiveResource {
    pub handle: i64,
    pub release: String,
    pub lib: String,
    pub label: String,
    pub args: Vec<Value>,
    pub arg_kinds: Vec<ffi::Kind>,
    pub abi: Option<libffi::middle::FfiAbi>,
    pub seq: u64,
}

/// Thread-safe table of live `@resource` handles owned by a [`Vm`].
#[derive(Default)]
pub(crate) struct ResourceTable {
    seq: AtomicU64,
    live: Mutex<Vec<LiveResource>>,
}

impl ResourceTable {
    /// Current monotonic acquisition counter (pass to [`Self::take_since`]).
    pub fn count(&self) -> u64 {
        self.seq.load(Ordering::Relaxed)
    }

    /// Records a newly acquired resource handle if the return value is valid.
    pub fn record_acquire(
        &self,
        spec: &ResourceSpec,
        sig: &ffi::Signature,
        call_args: &[Value],
        ret: &Value,
    ) {
        let ResourceSpec::Acquire {
            release,
            lib,
            label,
            invalid,
            arg_indices,
        } = spec
        else {
            return;
        };
        let Value::Int(handle) = *ret else {
            return;
        };
        // Check validity of the returned handle.
        let is_valid = match invalid {
            Some(bad) => handle != *bad,
            None => match sig.ret {
                ffi::Kind::Int { signed: true, .. } => handle >= 0,
                ffi::Kind::Ptr | ffi::Kind::Int { signed: false, .. } => handle != 0,
                _ => handle != 0,
            },
        };
        if !is_valid {
            return;
        }
        let mut release_args = Vec::with_capacity(arg_indices.len());
        let mut release_kinds = Vec::with_capacity(arg_indices.len());
        for &slot in arg_indices {
            match slot {
                None => {
                    release_args.push(ret.clone());
                    release_kinds.push(sig.ret);
                }
                Some(idx) => {
                    let Some(v) = call_args.get(idx) else { return };
                    let Some(&k) = sig.params.get(idx) else { return };
                    release_args.push(v.clone());
                    release_kinds.push(k);
                }
            }
        }
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        self.live.lock().push(LiveResource {
            handle,
            release: release.clone(),
            lib: lib.clone(),
            label: label.clone(),
            args: release_args,
            arg_kinds: release_kinds,
            abi: sig.abi,
            seq,
        });
    }

    /// Untracks the most recently acquired live resource matching `handle` (called on normal release).
    pub fn record_release(&self, handle: i64) {
        let mut live = self.live.lock();
        if let Some(pos) = live.iter().rposition(|r| r.handle == handle) {
            live.remove(pos);
        }
    }

    /// Drains all live resources acquired after `since`, returned in LIFO order (newest first).
    pub fn take_since(&self, since: u64) -> Vec<LiveResource> {
        let mut live = self.live.lock();
        let mut taken = Vec::new();
        let mut i = 0;
        while i < live.len() {
            if live[i].seq > since {
                taken.push(live.remove(i));
            } else {
                i += 1;
            }
        }
        taken.reverse();
        taken
    }

    /// Returns a snapshot of all currently unclosed resources.
    pub fn snapshot(&self) -> Vec<LiveResourceInfo> {
        self.live
            .lock()
            .iter()
            .map(|r| LiveResourceInfo {
                label: r.label.clone(),
                release: r.release.clone(),
                handle: r.handle,
            })
            .collect()
    }

    /// Renders a human-readable leak report for any unclosed resources (empty if clean).
    pub fn render_report(&self) -> String {
        let items = self.snapshot();
        if items.is_empty() {
            return String::new();
        }
        let mut out = format!(
            "unclosed resources: {} handle{} never released\n",
            items.len(),
            if items.len() == 1 { "" } else { "s" }
        );
        for item in &items {
            out.push_str(&format!(
                "  {} (handle {}, release with `{}`)\n",
                item.label, item.handle, item.release
            ));
        }
        out
    }
}

/// Parses `resource_args` attribute text like `"ret,1"` into `[None, Some(1)]`.
pub(crate) fn parse_arg_indices(spec: &str) -> Vec<Option<usize>> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if p == "ret" || p == ".ret" {
            out.push(None);
        } else if let Ok(idx) = p.parse::<usize>() {
            out.push(Some(idx));
        }
    }
    if out.is_empty() {
        out.push(None);
    }
    out
}
