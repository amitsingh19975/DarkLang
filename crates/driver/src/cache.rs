//! Two-level build caching for `dark-lang-driver`:
//!
//! - **Level 1 (Artifact & Test Binary Cache)** (`build/.cache/`): fingerprints compiler binary,
//!   `JobConfig`, project `.dk` files, resolved dependencies, compiled C archives, `pkg-config`
//!   flags, and `std` sources so unchanged `dark build`, `dark run`, and `dark test` skip
//!   frontend + lowering + AOT codegen completely.
//! - **Level 2 (`build.dk` Runner DIL Cache)** (`build/.runner/`): caches the lowered DIL text of
//!   `build.dk` so unchanged invocations load directly into the DIL VM without re-compiling
//!   `build.dk` + `std`.
//!
//! Bypass both caches with `--no-cache` or `DARK_NO_CACHE=1`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

use crate::TestEntry;
use crate::compile::JobConfig;

static NO_CACHE: AtomicBool = AtomicBool::new(false);

/// Enables or disables build caching for the current process (set by `--no-cache`).
pub(crate) fn set_disabled(disabled: bool) {
    NO_CACHE.store(disabled, Ordering::Relaxed);
}

/// Returns `true` when caching is disabled via `--no-cache` or `DARK_NO_CACHE=1`.
pub(crate) fn is_disabled() -> bool {
    if NO_CACHE.load(Ordering::Relaxed) {
        return true;
    }
    std::env::var("DARK_NO_CACHE")
        .ok()
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"))
}

/// 256-bit streaming content/metadata fingerprint in four lanes, 32 bytes at a time, reduced to 128-bit hex.
#[derive(Clone, Debug)]
pub(crate) struct Fingerprint {
    lanes: [u64; 4],
    total_len: u64,
}

impl Default for Fingerprint {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Each new lane is a bijection of its input word, so a change in one word of a block always changes the state: the word
/// goes in once, and nothing mixed in with it can cancel it. The neighbouring lane spreads it on the next block.
#[inline(always)]
fn mix_block(lanes: [u64; 4], block: [u64; 4]) -> [u64; 4] {
    std::array::from_fn(|i| mix64(lanes[i] ^ block[i]).wrapping_add(lanes[(i + 1) % 4].rotate_left(23)))
}

impl Fingerprint {
    pub fn new() -> Self {
        Self {
            lanes: [
                0xcbf2_9ce4_8422_2325,
                0x8422_2325_cbf2_9ce4,
                0x9e37_79b9_7f4a_7c15,
                0x517c_c1b7_2722_0a95,
            ],
            total_len: 0,
        }
    }

    pub fn update_bytes(&mut self, bytes: &[u8]) {
        self.total_len = self.total_len.wrapping_add(bytes.len() as u64);
        let mut chunks = bytes.chunks_exact(32);
        let mut acc = self.lanes;
        for chunk in &mut chunks {
            let block = [
                u64::from_le_bytes(chunk[0..8].try_into().unwrap()),
                u64::from_le_bytes(chunk[8..16].try_into().unwrap()),
                u64::from_le_bytes(chunk[16..24].try_into().unwrap()),
                u64::from_le_bytes(chunk[24..32].try_into().unwrap()),
            ];
            acc = mix_block(acc, block);
        }
        let tail = chunks.remainder();
        if !tail.is_empty() {
            let mut pad = [0u8; 32];
            pad[..tail.len()].copy_from_slice(tail);
            pad[31] = tail.len() as u8;
            let block = [
                u64::from_le_bytes(pad[0..8].try_into().unwrap()),
                u64::from_le_bytes(pad[8..16].try_into().unwrap()),
                u64::from_le_bytes(pad[16..24].try_into().unwrap()),
                u64::from_le_bytes(pad[24..32].try_into().unwrap()),
            ];
            acc = mix_block(acc, block);
        }
        self.lanes = acc;
    }

    pub fn update_u64(&mut self, v: u64) {
        self.update_bytes(&v.to_le_bytes());
    }

    pub fn update_i64(&mut self, v: i64) {
        self.update_bytes(&v.to_le_bytes());
    }

    pub fn update_bool(&mut self, v: bool) {
        self.update_bytes(&[u8::from(v)]);
    }

    pub fn update_str(&mut self, s: &str) {
        self.update_u64(s.len() as u64);
        self.update_bytes(s.as_bytes());
    }

    pub fn update_opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(v) => {
                self.update_bool(true);
                self.update_str(v);
            }
            None => self.update_bool(false),
        }
    }

    /// Hashes the current compiler executable's size and modification timestamp so any rebuild
    /// of `dark` automatically invalidates all caches.
    pub fn update_compiler_identity(&mut self) {
        self.update_str("dark-cache-v1");
        if let Ok(exe) = std::env::current_exe() {
            self.update_file_stat(&exe);
        }
    }

    /// Hashes a file's path, size, and mtime nanos (fast stat-only check).
    pub fn update_file_stat(&mut self, path: &Path) {
        self.update_str(&path.to_string_lossy());
        if let Ok(meta) = std::fs::metadata(path) {
            self.update_u64(meta.len());
            let nanos = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            self.update_bytes(&nanos.to_le_bytes());
        } else {
            self.update_u64(u64::MAX);
        }
    }

    /// Hashes a file's path and full byte contents.
    pub fn update_file_content(&mut self, path: &Path) {
        self.update_str(&path.to_string_lossy());
        if let Ok(bytes) = std::fs::read(path) {
            self.update_u64(bytes.len() as u64);
            self.update_bytes(&bytes);
        } else {
            self.update_u64(u64::MAX);
        }
    }

    /// Hashes all `.dk` files under `dir` by sorted relative path + stat (len + mtime nanos).
    pub fn update_dir_dk_stat(&mut self, dir: &Path) {
        let mut paths = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(cur) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&cur) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if p.is_dir() {
                    if !name_str.starts_with('.') && name_str != "build" {
                        stack.push(p);
                    }
                } else if name_str.ends_with(".dk") {
                    paths.push(p);
                }
            }
        }
        paths.sort();
        self.update_u64(paths.len() as u64);
        for p in paths {
            self.update_file_stat(&p);
        }
    }

    /// Hashes all compilation-relevant fields of [`JobConfig`].
    pub fn update_job_config(&mut self, cfg: &JobConfig) {
        self.update_i64(cfg.mode);
        self.update_i64(cfg.opt);
        self.update_i64(cfg.safety);
        self.update_i64(cfg.verify);
        self.update_bool(cfg.verify_unused);
        self.update_i64(cfg.unproven);
        self.update_i64(cfg.contracts);
        self.update_bytes(&[dark_lang_frontend::workspace::check_elim() as u8]);
        self.update_bytes(&[cfg.fast_math_mask]);
        self.update_i64(cfg.libs);
        self.update_bool(cfg.check_only);
        self.update_opt_str(cfg.target_triple.as_deref());
        self.update_opt_str(cfg.emit_llvm_ir.as_deref());
        self.update_opt_str(cfg.emit_asm.as_deref());
        self.update_opt_str(cfg.emit_obj.as_deref());
        self.update_bool(cfg.strip);
        self.update_bool(cfg.static_link);
        self.update_bool(cfg.gc_sections);
        self.update_i64(match cfg.link_libc {
            None => -1,
            Some(false) => 0,
            Some(true) => 1,
        });
        self.update_opt_str(cfg.sysroot.as_deref());
        self.update_opt_str(cfg.registry.as_deref());
        self.update_u64(cfg.links.len() as u64);
        for (k, n) in &cfg.links {
            self.update_i64(*k);
            self.update_str(n);
        }
        self.update_u64(cfg.link_args.len() as u64);
        for a in &cfg.link_args {
            self.update_str(a);
        }
        self.update_u64(cfg.llvm_args.len() as u64);
        for a in &cfg.llvm_args {
            self.update_str(a);
        }
        self.update_u64(cfg.defines.len() as u64);
        for (k, v) in &cfg.defines {
            self.update_str(k);
            self.update_str(v);
        }
        self.update_opt_str(cfg.test_filter.as_deref());
        self.update_bool(cfg.preludes_cleared);
        self.update_u64(cfg.added_preludes.len() as u64);
        for p in &cfg.added_preludes {
            self.update_str(p);
        }
        self.update_u64(cfg.removed_preludes.len() as u64);
        for p in &cfg.removed_preludes {
            self.update_str(p);
        }
        let mut opt_deps: Vec<&String> = cfg.dep_options.keys().collect();
        opt_deps.sort();
        self.update_u64(opt_deps.len() as u64);
        for dep_name in opt_deps {
            self.update_str(dep_name);
            let opts = &cfg.dep_options[dep_name];
            self.update_u64(opts.len() as u64);
            for o in opts {
                self.update_str(&o.key);
                self.update_u64(u64::from(o.kind));
                self.update_str(&o.text_val);
                self.update_i64(o.int_val);
                self.update_bool(o.bool_val);
            }
        }
        let mut trust_deps: Vec<&String> = cfg.dep_trusted.keys().collect();
        trust_deps.sort();
        self.update_u64(trust_deps.len() as u64);
        for dep_name in trust_deps {
            self.update_str(dep_name);
            self.update_bool(cfg.dep_trusted[dep_name]);
        }
    }

    pub fn finish_hex(&self) -> String {
        let arr = self.lanes;
        let h1 = mix64(arr[0] ^ arr[2].rotate_left(29) ^ self.total_len);
        let h2 = mix64(arr[1] ^ arr[3].rotate_left(37) ^ h1.rotate_left(17));
        format!("{h1:016x}{h2:016x}")
    }
}

fn safe_cache_name(key: &str) -> String {
    key.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect()
}

// -------------------------------------------------------------------------------------------------
// Level 2: `build.dk` Runner DIL Cache (`~/.dark/cache/runner/<fp>.dil` + `build/.runner/`)
// -------------------------------------------------------------------------------------------------

fn global_runner_cache_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("DARK_CACHE_DIR")
        && !dir.is_empty()
    {
        return Some(PathBuf::from(dir).join("runner"));
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()?;
    if home.is_empty() {
        return None;
    }
    Some(PathBuf::from(home).join(".dark").join("cache").join("runner"))
}

/// Computes a project-independent content fingerprint for a prepared `build.dk` runner program
/// so every project using `default/build.dk` (or an identical `build.dk`) shares one cached binary DIL.
pub(crate) fn runner_fingerprint(program_file: &Path, entry: &str, lib_dir: &str) -> String {
    let mut fp = Fingerprint::new();
    fp.update_compiler_identity();
    fp.update_str("runner-dilb-v5");
    fp.update_str(entry);
    if let Ok(bytes) = std::fs::read(program_file) {
        fp.update_u64(bytes.len() as u64);
        fp.update_bytes(&bytes);
    } else {
        fp.update_u64(u64::MAX);
    }
    fp.update_dir_dk_stat(&Path::new(lib_dir).join("std"));
    fp.finish_hex()
}

/// Loads `(entry_symbol, dilb_bytes)` from the global runner cache (`~/.dark/cache/runner/`)
/// or local `build/.runner/` when the cached fingerprint matches.
pub(crate) fn load_runner_dilb(root: &Path, expected_fp: &str) -> Option<(String, Vec<u8>)> {
    if is_disabled() {
        return None;
    }
    if let Some(gdir) = global_runner_cache_dir() {
        let meta_path = gdir.join(format!("{expected_fp}.bmeta"));
        let dilb_path = gdir.join(format!("{expected_fp}.dilb"));
        if let (Ok(entry_sym), Ok(bytes)) =
            (std::fs::read_to_string(&meta_path), std::fs::read(&dilb_path))
        {
            let entry_sym = entry_sym.trim();
            if !entry_sym.is_empty() {
                return Some((entry_sym.to_owned(), bytes));
            }
        }
    }
    let dir = root.join("build").join(".runner");
    let meta = std::fs::read_to_string(dir.join("build.bmeta")).ok()?;
    let mut lines = meta.lines();
    let stored_fp = lines.next()?;
    let entry_sym = lines.next()?;
    if stored_fp != expected_fp || entry_sym.is_empty() {
        return None;
    }
    let bytes = std::fs::read(dir.join("build.dilb")).ok()?;
    Some((entry_sym.to_owned(), bytes))
}

/// Saves `(entry_symbol, dilb_bytes)` to `~/.dark/cache/runner/` (and local `build/.runner/` as fallback).
pub(crate) fn save_runner_dilb(root: &Path, fp: &str, entry_sym: &str, bytes: &[u8]) {
    if is_disabled() {
        return;
    }
    if let Some(gdir) = global_runner_cache_dir()
        && std::fs::create_dir_all(&gdir).is_ok()
    {
        let dilb_path = gdir.join(format!("{fp}.dilb"));
        let meta_path = gdir.join(format!("{fp}.bmeta"));
        if std::fs::write(&dilb_path, bytes).is_ok() {
            let _ = std::fs::write(&meta_path, format!("{entry_sym}\n"));
        }
    }
    let dir = root.join("build").join(".runner");
    let _ = std::fs::create_dir_all(&dir);
    if std::fs::write(dir.join("build.dilb"), bytes).is_ok() {
        let _ = std::fs::write(dir.join("build.bmeta"), format!("{fp}\n{entry_sym}\n"));
    }
}

/// Loads `(entry_symbol, dil_text)` from the global runner cache (`~/.dark/cache/runner/`)
/// or local `build/.runner/` when the cached fingerprint matches.
pub(crate) fn load_runner_dil(root: &Path, expected_fp: &str) -> Option<(String, String)> {
    if is_disabled() {
        return None;
    }
    if let Some(gdir) = global_runner_cache_dir() {
        let meta_path = gdir.join(format!("{expected_fp}.meta"));
        let dil_path = gdir.join(format!("{expected_fp}.dil"));
        if let (Ok(entry_sym), Ok(dil)) =
            (std::fs::read_to_string(&meta_path), std::fs::read_to_string(&dil_path))
        {
            let entry_sym = entry_sym.trim();
            if !entry_sym.is_empty() {
                return Some((entry_sym.to_owned(), dil));
            }
        }
    }
    let dir = root.join("build").join(".runner");
    let meta = std::fs::read_to_string(dir.join("build.meta")).ok()?;
    let mut lines = meta.lines();
    let stored_fp = lines.next()?;
    let entry_sym = lines.next()?;
    if stored_fp != expected_fp || entry_sym.is_empty() {
        return None;
    }
    let dil = std::fs::read_to_string(dir.join("build.dil")).ok()?;
    Some((entry_sym.to_owned(), dil))
}

/// Saves `(entry_symbol, dil_text)` to `~/.dark/cache/runner/` (and local `build/.runner/` as fallback).
pub(crate) fn save_runner_dil(root: &Path, fp: &str, entry_sym: &str, dil_text: &str) {
    if is_disabled() {
        return;
    }
    if let Some(gdir) = global_runner_cache_dir()
        && std::fs::create_dir_all(&gdir).is_ok()
    {
        let dil_path = gdir.join(format!("{fp}.dil"));
        let meta_path = gdir.join(format!("{fp}.meta"));
        if std::fs::write(&dil_path, dil_text).is_ok() {
            let _ = std::fs::write(&meta_path, format!("{entry_sym}\n"));
        }
    }
    let dir = root.join("build").join(".runner");
    let _ = std::fs::create_dir_all(&dir);
    if std::fs::write(dir.join("build.dil"), dil_text).is_ok() {
        let _ = std::fs::write(dir.join("build.meta"), format!("{fp}\n{entry_sym}\n"));
    }
}

// -------------------------------------------------------------------------------------------------
// Level 1: Artifact & Test Binary Fingerprint Cache (`build/.cache/`)
// -------------------------------------------------------------------------------------------------

fn artifact_hash_path(root: &Path, output_rel: &str) -> PathBuf {
    root.join("build")
        .join(".cache")
        .join(format!("{}.hash", safe_cache_name(output_rel)))
}

/// `dil_text` with its value names (`%r2764`) numbered in the order they first appear. A value's number depends on how often lowering
/// had to wait and start a function again, which differs from build to build of the same source; the code does not. Text in quotes
/// (symbol names, an `asm` template with its own `%`) is left as it is.
fn canonical_values(dil_text: &str) -> String {
    let mut out = String::with_capacity(dil_text.len());
    let mut numbers: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let bytes = dil_text.as_bytes();
    let (mut from, mut i, mut quoted) = (0, 0, false);
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if quoted => i += 1,
            b'"' => quoted = !quoted,
            b'%' if !quoted => {
                let end = (i + 1..bytes.len()).find(|&k| !(bytes[k].is_ascii_alphanumeric() || bytes[k] == b'_')).unwrap_or(bytes.len());
                let next = numbers.len();
                let number = *numbers.entry(&dil_text[i + 1..end]).or_insert(next);
                out.push_str(&dil_text[from..=i]);
                let _ = write!(out, "{number}");
                (from, i) = (end, end);
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    out.push_str(&dil_text[from..]);
    out
}

/// Computes a content-addressed fingerprint for a lowered DIL module + AOT codegen settings,
/// used for the Level 3 object cache (`build/.cache/obj/<fp>.o`).
pub(crate) fn object_fingerprint(dil_text: &str, cfg: &JobConfig) -> String {
    let mut fp = Fingerprint::new();
    fp.update_compiler_identity();
    fp.update_str("aot-obj-v1");
    fp.update_str(&canonical_values(dil_text));
    fp.update_i64(cfg.mode);
    fp.update_i64(cfg.opt);
    fp.update_i64(cfg.safety);
    fp.update_u64(u64::from(cfg.fast_math_mask));
    fp.update_opt_str(cfg.target_triple.as_deref());
    fp.update_bool(cfg.strip);
    fp.update_bool(cfg.static_link);
    fp.update_bool(cfg.gc_sections);
    fp.update_u64(match cfg.link_libc {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    });
    fp.update_opt_str(cfg.sysroot.as_deref());
    for a in &cfg.llvm_args {
        fp.update_str(a);
    }
    fp.finish_hex()
}

/// Returns `true` if `output_rel` exists on disk and its stored fingerprint matches `expected_fp`.
pub(crate) fn is_artifact_fresh(root: &Path, output_rel: &str, expected_fp: &str) -> bool {
    if is_disabled() || output_rel.is_empty() {
        return false;
    }
    let out_path = root.join(output_rel);
    if !out_path.is_file() {
        return false;
    }
    std::fs::read_to_string(artifact_hash_path(root, output_rel))
        .ok()
        .is_some_and(|s| s.trim() == expected_fp)
}

/// Records `fp` for `output_rel` after a successful build.
pub(crate) fn save_artifact_hash(root: &Path, output_rel: &str, fp: &str) {
    if is_disabled() || output_rel.is_empty() {
        return;
    }
    let path = artifact_hash_path(root, output_rel);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, fp);
}

pub(crate) fn escape_field(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

pub(crate) fn unescape_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn test_cache_base(root: &Path, bin_path: &Path) -> PathBuf {
    let key = bin_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("test_bin");
    root.join("build")
        .join(".cache")
        .join(format!("test_{}", safe_cache_name(key)))
}

/// Loads cached [`TestEntry`] metadata if `bin_path` exists and its fingerprint matches `expected_fp`.
pub(crate) fn load_test_cache(
    root: &Path,
    bin_path: &Path,
    expected_fp: &str,
) -> Option<Vec<TestEntry>> {
    if is_disabled() || !bin_path.is_file() {
        return None;
    }
    let base = test_cache_base(root, bin_path);
    let stored = std::fs::read_to_string(base.with_extension("hash")).ok()?;
    if stored.trim() != expected_fp {
        return None;
    }
    let meta = std::fs::read_to_string(base.with_extension("tests")).ok()?;
    let mut tests = Vec::new();
    for line in meta.lines() {
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() < 4 {
            return None;
        }
        let name = unescape_field(parts[0]);
        let slow = parts[1] == "1";
        let ignore = parts[2].strip_prefix('S').map(unescape_field);
        let panics = parts[3].strip_prefix('S').map(unescape_field);
        let module = parts.get(4).map(|s| unescape_field(s)).unwrap_or_default();
        tests.push(TestEntry {
            name,
            module,
            slow,
            ignore,
            panics,
            detail: None,
        });
    }
    Some(tests)
}

/// Saves `fp` and discovered [`TestEntry`] metadata for `bin_path`.
pub(crate) fn save_test_cache(
    root: &Path,
    bin_path: &Path,
    fp: &str,
    tests: &[TestEntry],
) {
    if is_disabled() {
        return;
    }
    let base = test_cache_base(root, bin_path);
    if let Some(parent) = base.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut meta = String::new();
    for t in tests {
        let ign = match &t.ignore {
            Some(s) => format!("S{}", escape_field(s)),
            None => "N".to_owned(),
        };
        let pan = match &t.panics {
            Some(s) => format!("S{}", escape_field(s)),
            None => "N".to_owned(),
        };
        meta.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\n",
            escape_field(&t.name),
            u8::from(t.slow),
            ign,
            pan,
            escape_field(&t.module)
        ));
    }
    if std::fs::write(base.with_extension("tests"), meta).is_ok() {
        let _ = std::fs::write(base.with_extension("hash"), fp);
    }
}

#[cfg(test)]
mod canonical_tests {
    use super::canonical_values;

    #[test]
    fn value_numbers_do_not_matter_but_which_value_is_which_does() {
        let module = |x: &str, y: &str, r: &str, call: &str| format!("%r{x} = c 1\n%r{y} = c 2\n%r{r} = {call}\n");
        let a = module("3", "4", "5", "f(%r3, %r4) \"%eax\"");
        assert_eq!(canonical_values(&a), canonical_values(&module("7", "8", "9", "f(%r7, %r8) \"%eax\"")));
        // operands the other way round, another operand, another register inside a string
        for call in ["f(%r4, %r3) \"%eax\"", "f(%r3, %r3) \"%eax\"", "f(%r3, %r4) \"%ebx\""] {
            assert_ne!(canonical_values(&a), canonical_values(&module("3", "4", "5", call)), "{call}");
        }
    }
}

#[cfg(test)]
mod fingerprint_tests {
    #[test]
    fn a_flag_always_changes_the_fingerprint() {
        // a one-byte block, after many different states, as a build setting is
        for seed in 0..20_000u64 {
            let of = |flag: bool| {
                let mut fp = super::Fingerprint::new();
                fp.update_u64(seed);
                fp.update_bool(flag);
                fp.update_str("after");
                fp.finish_hex()
            };
            assert_ne!(of(false), of(true), "seed {seed}");
        }
    }
}
