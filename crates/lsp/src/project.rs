//! Which files make up the project around an open `.dk` file.
//!
//! The compiler mounts a package's folder recursively and names each file by its path relative to that folder
//! (`util/strings.dk` is module `util.strings`; `use .strings` inside `util/` finds it). The LSP mounts the
//! project the same way: the workspace folder containing the file (or, with no workspace, the file's own folder),
//! skipping hidden folders (`.git`, `.dark`), build output and the standard library, capped so a huge tree
//! cannot make every keystroke slow.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Most project files mounted next to the open one; a bigger tree falls back to the file's own folder.
pub const MAX_PROJECT_FILES: usize = 300;
/// Most directory entries (files and folders) one scan may look at. A file with no workspace around it can sit in a
/// huge folder (`~`, `/`): the scan gives up there instead of walking the disk on every keystroke.
const MAX_ENTRIES: usize = 4000;
const MAX_DEPTH: usize = 12;

static WORKSPACE_ROOTS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Tests that change the process-wide workspace roots hold this so they cannot interleave.
#[cfg(test)]
pub(crate) static ROOTS_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Sets the editor's workspace folders (from `initialize`).
pub fn set_workspace_roots(roots: Vec<PathBuf>) {
    let canon = roots.into_iter().map(|r| std::fs::canonicalize(&r).unwrap_or(r)).collect();
    *WORKSPACE_ROOTS.lock().unwrap_or_else(|e| e.into_inner()) = canon;
}

/// A `.dk` file of the project: its path, and its module-style name relative to the project root (`util/strings.dk`).
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectFile {
    pub rel: String,
    pub path: PathBuf,
}

/// A path with symlinks resolved, also for a file that is not on disk yet (an unsaved buffer): its folder is
/// resolved and the name kept.
pub fn canonical_path(p: &Path) -> PathBuf {
    if let Ok(c) = std::fs::canonicalize(p) {
        return c;
    }
    match (p.parent().and_then(|d| std::fs::canonicalize(d).ok()), p.file_name()) {
        (Some(dir), Some(name)) => dir.join(name),
        _ => p.to_path_buf(),
    }
}

/// The folder a file's project is rooted at: the innermost workspace folder containing it, else its own folder.
pub fn project_root_for(file: &Path) -> Option<PathBuf> {
    let file = canonical_path(file);
    let own = file.parent()?.to_path_buf();
    let roots = WORKSPACE_ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    roots
        .iter()
        .filter(|r| file.starts_with(r))
        .max_by_key(|r| r.components().count())
        .cloned()
        .or(Some(own))
}

fn skipped(name: &str) -> bool {
    name.starts_with('.') || matches!(name, "target" | "node_modules" | "build" | "dist" | "out")
}

/// Every `.dk` file under `root` (sorted by path), except those inside `skip` folders. `None` when there are more
/// than [`MAX_PROJECT_FILES`] of them, or the tree is too big to scan ([`MAX_ENTRIES`]).
pub fn discover(root: &Path, skip: &[PathBuf]) -> Option<Vec<ProjectFile>> {
    let mut out: Vec<ProjectFile> = Vec::new();
    let mut seen = 0usize;
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            seen += 1;
            if seen > MAX_ENTRIES {
                return None;
            }
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_dir() {
                let canon = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
                if depth < MAX_DEPTH && !skipped(&name) && !skip.iter().any(|s| canon.starts_with(s)) {
                    stack.push((path, depth + 1));
                }
            } else if ft.is_file() && path.extension().and_then(|e| e.to_str()) == Some("dk") && !name.starts_with('.') {
                let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
                out.push(ProjectFile { rel, path });
                if out.len() > MAX_PROJECT_FILES {
                    return None;
                }
            }
        }
    }
    out.sort_by(|a, b| a.rel.cmp(&b.rel));
    Some(out)
}

/// Only the `.dk` files directly in `dir` (the model before project discovery): what is used when a recursive scan
/// is not possible.
fn flat_siblings(dir: &Path) -> Vec<ProjectFile> {
    let mut out: Vec<ProjectFile> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| {
            let path = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            (path.extension().and_then(|x| x.to_str()) == Some("dk") && !name.starts_with('.'))
                .then(|| ProjectFile { rel: name, path })
        })
        .collect();
    out.sort_by(|a, b| a.rel.cmp(&b.rel));
    out.truncate(64);
    out
}

/// A recent scan, reused for a moment: analysis runs on every keystroke and the project's file list barely changes.
struct CachedScan {
    root: PathBuf,
    at: Instant,
    files: Vec<ProjectFile>,
}
static SCAN_CACHE: Mutex<Option<CachedScan>> = Mutex::new(None);
const SCAN_TTL: Duration = Duration::from_millis(1500);

/// Forgets the cached scan (a file was created, deleted or renamed).
pub fn invalidate_scan() {
    *SCAN_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// The project files around `file`: from its workspace root; when that tree is too big to scan, from the file's own
/// folder; when that is too big as well, just the `.dk` files next to it. Returns the root the names are relative to
/// and the files (which include `file` itself when it is on disk).
pub fn project_files(file: &Path, skip: &[PathBuf]) -> Option<(PathBuf, Vec<ProjectFile>)> {
    let root = project_root_for(file)?;
    if let Some(c) = SCAN_CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
        && c.root == root
        && c.at.elapsed() < SCAN_TTL
    {
        return Some((root, c.files.clone()));
    }
    let own = canonical_path(file).parent()?.to_path_buf();
    let (root, files) = if let Some(files) = discover(&root, skip) {
        (root, files)
    } else if let Some(files) = discover(&own, skip) {
        (own, files)
    } else {
        let files = flat_siblings(&own);
        (own, files)
    };
    *SCAN_CACHE.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(CachedScan { root: root.clone(), at: Instant::now(), files: files.clone() });
    Some((root, files))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(root: &Path, rel: &str, text: &str) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    #[test]
    fn discovers_nested_modules_and_skips_hidden_build_and_library_folders() {
        let _lock = ROOTS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!("dark_lsp_project_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        write(&root, "main.dk", "");
        write(&root, "util/strings.dk", "");
        write(&root, "util/deep/x.dk", "");
        write(&root, ".dark/interop/gen.dk", "");
        write(&root, "target/out.dk", "");
        write(&root, "vendor/lib/std/core.dk", "");
        write(&root, "notes.txt", "");
        let skip = vec![std::fs::canonicalize(root.join("vendor")).unwrap()];
        let rels: Vec<String> = discover(&root, &skip).unwrap().into_iter().map(|f| f.rel).collect();
        assert_eq!(rels, ["main.dk", "util/deep/x.dk", "util/strings.dk"]);
        // the workspace folder, when known, is the root; otherwise the file's own folder
        let canon = std::fs::canonicalize(&root).unwrap();
        assert_eq!(project_root_for(&root.join("util/strings.dk")), Some(canon.join("util")));
        set_workspace_roots(vec![root.clone()]);
        invalidate_scan();
        assert_eq!(project_root_for(&root.join("util/strings.dk")), Some(canon));
        set_workspace_roots(Vec::new());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_tree_too_big_to_scan_gives_up_instead_of_walking_the_disk() {
        let root = std::env::temp_dir().join(format!("dark_lsp_bigtree_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // MAX_ENTRIES + 1 plain files, none of them `.dk`: more than a scan may look at.
        std::fs::create_dir_all(&root).unwrap();
        for i in 0..=MAX_ENTRIES {
            std::fs::write(root.join(format!("f{i}.txt")), "").unwrap();
        }
        write(&root, "main.dk", "");
        assert!(discover(&root, &[]).is_none(), "the scan must be bounded");
        // `project_files` still answers, with just the `.dk` files beside the open one
        let _lock = ROOTS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_workspace_roots(Vec::new());
        invalidate_scan();
        let (_, files) = project_files(&root.join("main.dk"), &[]).expect("falls back");
        assert_eq!(files.iter().map(|f| f.rel.as_str()).collect::<Vec<_>>(), ["main.dk"]);
        std::fs::remove_dir_all(&root).ok();
    }
}
