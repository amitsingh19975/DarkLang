use std::ops::Deref;
use std::sync::{Arc, OnceLock, RwLock};

use dark_lang_adt::map::{AppendVec, ConcurrentMap};
use dark_lang_common::index::Index;
use dark_lang_common::lexer::source_manager::SourceManager;
use dark_lang_common::lexer::token_buffer::TokenIndex;

use crate::ids::{FileId, PackageId};
use crate::names::scope::Scope;
use crate::syntax::{Tok, Tokens, Tree};

pub struct SourceFile {
    pub package: PackageId,
    /// Its module's name: the file's name without `.dk` (`syntax` for `syntax.dk`).
    pub module: String,
    pub text: Arc<SourceManager>,
    /// Shared: the IR context's `SourceRegistry` holds it too, so lowered IR is located in it (frontend-arch.md section 10).
    pub lexed: OnceLock<Arc<Tokens>>,
    /// Set once by the file's `ParseTask` (the file's `Parsed` stage says it is there).
    pub tree: OnceLock<Tree>,
    /// Its names, set once by its `DeclareTask` (its `Declared` stage says they are there).
    pub scope: OnceLock<Scope>,
    /// Temporary partial scope visible only to this file's own lookups while expanding top-level `using #if` blocks.
    pub(crate) staging_scope: RwLock<Option<Arc<Scope>>>,
    /// Cached transitive `visible_modules` closure once this file and all reachable scopes are declared.
    pub(crate) visible_modules_cache: OnceLock<Box<[FileId]>>,
    /// Cached compiled `Forms` exported by this file for `(group=0, namespaced=false)` (reused by all files with
    /// this file as their sole implicit syntax provider, e.g. 80+ non-core `std/*.dk` files).
    pub(crate) exported_forms_g0: OnceLock<Arc<crate::syntax::forms::Forms>>,
    /// Cached compiled `Forms` exported by this file for `(group=1, namespaced=false)` (reused by all files importing
    /// this syntax module via `use.syntax .syntax`, e.g. `core/*.dk` files importing `core/syntax.dk`).
    pub(crate) exported_forms_g1: OnceLock<Arc<crate::syntax::forms::Forms>>,
    /// What a scan of its tokens found, once they are lexed: whether it exports syntax, and its syntax imports.
    scan: OnceLock<Scan>,
}

/// A `use.syntax` line (frontend-syntax.md section 6): the module whose forms it imports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyntaxImport {
    /// The token `use` is at: the parser finds the import again by it.
    pub at: usize,
    /// The package, by name; none for a relative path (`.syntax`: this package).
    pub package: Option<String>,
    pub module: String,
    /// `ns :: use.syntax ...`: its forms are written after `ns.`.
    pub namespaced: bool,
}

#[derive(Default)]
struct Scan {
    exports_syntax: bool,
    imports: Vec<SyntaxImport>,
}

/// Borrowed finalized scope (zero overhead) or staging `Arc<Scope>` while a file expands top-level `using #if`.
pub(crate) enum ScopeRef<'a> {
    Final(&'a Scope),
    Staging(Arc<Scope>),
}

impl ScopeRef<'_> {
    #[inline]
    pub(crate) fn is_final(&self) -> bool {
        matches!(self, ScopeRef::Final(_))
    }
}

impl Deref for ScopeRef<'_> {
    type Target = Scope;

    #[inline]
    fn deref(&self) -> &Scope {
        match self {
            ScopeRef::Final(s) => s,
            ScopeRef::Staging(s) => s,
        }
    }
}

impl SourceFile {
    /// Returns the finalized scope if declared, else the temporary staging scope while expanding top-level `using #if`.
    #[inline]
    pub(crate) fn lookup_scope(&self) -> Option<ScopeRef<'_>> {
        if let Some(s) = self.scope.get() {
            return Some(ScopeRef::Final(s));
        }
        self.staging_scope
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|s| ScopeRef::Staging(Arc::clone(s)))
    }

    pub(crate) fn set_staging_scope(&self, scope: Option<Arc<Scope>>) {
        *self.staging_scope.write().unwrap_or_else(|e| e.into_inner()) = scope;
    }

    /// Parent submodule namespace of this file (`"core"` for `"core.fmt"`, `None` for `"io"`).
    #[inline]
    pub fn parent_module(&self) -> Option<&str> {
        self.module.rsplit_once('.').map(|(parent, _)| parent)
    }

    /// Whether this file lives in the `core` submodule subtree (`"core"` or `"core.*"`).
    #[inline]
    pub fn is_core_module(&self) -> bool {
        self.module == "core" || self.module.starts_with("core.")
    }

    /// Whether the file exports syntax: it has a `fn.syntax` (section 16's registration scan; a false positive costs an
    /// unneeded wait, never a wrong parse).
    pub fn exports_syntax(&self) -> bool {
        self.scan().exports_syntax
    }

    /// Its `use.syntax` imports, in order: what its parse waits for.
    pub fn syntax_imports(&self) -> &[SyntaxImport] {
        &self.scan().imports
    }

    fn scan(&self) -> &Scan {
        self.scan.get_or_init(|| {
            let t = self.lexed.get().expect("the file is lexed");
            let text = |i: usize| t.get_token_text(TokenIndex::new(i as i32));
            let glued = |i: usize| {
                i < t.size()
                    && !t
                        .get_token_info(TokenIndex::new(i as i32))
                        .has_leading_space
            };
            let mut scan = Scan::default();
            let end = t.size().saturating_sub(1);
            // by kind and interned id: no token's text is read until a `.syntax` variant is found
            let ids = t.value_store.identifiers();
            let (syntax, fn_, use_) = (ids.intern("syntax"), ids.intern("fn"), ids.intern("use"));
            let kind = |i: usize| t.get_kind(TokenIndex::new(i as i32));
            let word = |i: usize| {
                (kind(i) == Tok::Identifier).then(|| t.get_identifier(TokenIndex::new(i as i32)))
            };
            for i in 0..end.saturating_sub(2) {
                if kind(i + 1) != Tok::Dot {
                    continue;
                }
                let variant = word(i + 2) == Some(syntax) && glued(i + 1) && glued(i + 2);
                if !variant {
                    continue;
                }
                let head = word(i);
                if head == Some(fn_) {
                    scan.exports_syntax = true;
                    continue;
                }
                if head != Some(use_) {
                    continue;
                }
                // `.a` / `.a.b` (relative to current module's folder) or `p.a` / `p.a.b`: segments up to the line's end
                let mut j = i + 3;
                let relative = j < end && kind(j) == Tok::Dot;
                if relative {
                    j += 1;
                }
                let mut segments = Vec::new();
                while j < end && kind(j) == Tok::Identifier {
                    segments.push(text(j).into_owned());
                    if !(j + 2 < end && kind(j + 1) == Tok::Dot && glued(j + 1)) {
                        break;
                    }
                    j += 2;
                }
                let (package, module) = if relative {
                    (None, segments.join("."))
                } else if segments.is_empty() {
                    (Some(String::new()), String::new())
                } else {
                    let pkg = segments[0].clone();
                    let mod_name = if segments.len() > 1 {
                        segments[1..].join(".")
                    } else {
                        "module".to_owned()
                    };
                    (Some(pkg), mod_name)
                };
                let namespaced = i >= 2
                    && t.get_kind(TokenIndex::new(i as i32 - 1)) == Tok::ColonColon
                    && t.get_kind(TokenIndex::new(i as i32 - 2)) == Tok::Identifier;
                scan.imports.push(SyntaxImport {
                    at: i,
                    package,
                    module,
                    namespaced,
                });
            }
            scan
        })
    }
}

struct PackageEntry {
    name: String,
    /// Files belonging to this package, in insertion order.
    files: AppendVec<FileId>,
    /// Module name -> first file with that module name in this package (O(1) lookup).
    modules: ConcurrentMap<String, FileId>,
}

#[derive(Default)]
pub struct Sources {
    files: AppendVec<SourceFile>,
    /// Each package's metadata and per-package file/module indices, by its id.
    packages: AppendVec<PackageEntry>,
    /// Package name -> first package with that name (O(1) lookup).
    package_by_name: ConcurrentMap<String, PackageId>,
    /// Cache for `Code.parse` synthetic fragments keyed by `(call_file, source_text)` so retries and loops
    /// reuse the same `FileId` + quote body `NodeId`.
    synthetic_code_cache: ConcurrentMap<(FileId, String), (FileId, crate::syntax::NodeId)>,
    /// Serializes `stages.add_file()` + `self.files.push(...)` for synthetic files (e.g. `Code.parse`).
    create_lock: std::sync::Mutex<()>,
}

impl Sources {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn add_package(&self, id: PackageId, name: &str) {
        let index = self.packages.push(PackageEntry {
            name: name.to_string(),
            files: AppendVec::new(),
            modules: ConcurrentMap::default(),
        });
        assert_eq!(
            index,
            id.index(),
            "packages and their units are added together"
        );
        self.package_by_name.entry(name.to_string()).or_insert(id);
    }

    pub(crate) fn insert(
        &self,
        id: FileId,
        package: PackageId,
        name: &str,
        text: Arc<SourceManager>,
    ) {
        let trimmed = name.strip_suffix(".dk").unwrap_or(name);
        let module = trimmed.replace(['/', '\\'], ".");
        let index = self.files.push(SourceFile {
            package,
            module: module.clone(),
            text,
            lexed: OnceLock::new(),
            tree: OnceLock::new(),
            scope: OnceLock::new(),
            staging_scope: RwLock::new(None),
            visible_modules_cache: OnceLock::new(),
            exported_forms_g0: OnceLock::new(),
            exported_forms_g1: OnceLock::new(),
            scan: OnceLock::new(),
        });

        assert_eq!(
            index,
            id.index(),
            "files and their units are added together"
        );
        let pkg = self
            .packages
            .get(package.index())
            .unwrap_or_else(|| panic!("{package} was never added"));
        pkg.files.push(id);
        pkg.modules.entry(module).or_insert(id);
    }

    /// Looks up a previously parsed `Code.parse` synthetic fragment for `(call_file, src)`.
    pub(crate) fn cached_synthetic_code(&self, call_file: FileId, src: &str) -> Option<(FileId, crate::syntax::NodeId)> {
        self.synthetic_code_cache.get(&(call_file, src.to_owned())).map(|v| *v)
    }

    /// Atomically adds a pre-lexed, pre-parsed, pre-scoped synthetic source file (used by `Code.parse` at compile time).
    /// Safe to call concurrently from parallel worker threads without touching package module tables.
    pub(crate) fn add_synthetic_parsed(
        &self,
        stages: &crate::units::Stages,
        call_file: FileId,
        src_key: String,
        body: crate::syntax::NodeId,
        package: PackageId,
        text: Arc<SourceManager>,
        lexed: Arc<Tokens>,
        tree: Tree,
        scope: Scope,
    ) -> (FileId, crate::syntax::NodeId) {
        let _guard = self.create_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = self.synthetic_code_cache.get(&(call_file, src_key.clone())) {
            return *existing;
        }
        let id = stages.add_file();
        let lexed_cell = OnceLock::new();
        let _ = lexed_cell.set(lexed);
        let tree_cell = OnceLock::new();
        let _ = tree_cell.set(tree);
        let scope_cell = OnceLock::new();
        let _ = scope_cell.set(scope);
        let index = self.files.push(SourceFile {
            package,
            module: format!("<code_parse_{}>", id.index()),
            text,
            lexed: lexed_cell,
            tree: tree_cell,
            scope: scope_cell,
            staging_scope: RwLock::new(None),
            visible_modules_cache: OnceLock::new(),
            exported_forms_g0: OnceLock::new(),
            exported_forms_g1: OnceLock::new(),
            scan: OnceLock::new(),
        });
        assert_eq!(index, id.index(), "synthetic files and their units are added together");
        stages.advance(stages.key(crate::units::UnitId::File(id), crate::units::FileStage::Imported));
        self.synthetic_code_cache.insert((call_file, src_key), (id, body));
        (id, body)
    }

    /// Adds a synthetic pre-lexed, pre-parsed, pre-scoped file generated by a `#[macro]` (`Change.add(Code)`).
    pub(crate) fn add_synthetic_macro_file(
        &self,
        stages: &crate::units::Stages,
        package: PackageId,
        text: Arc<SourceManager>,
        lexed: Arc<Tokens>,
        tree: Tree,
        scope: Scope,
    ) -> FileId {
        let _guard = self.create_lock.lock().unwrap_or_else(|e| e.into_inner());
        let id = stages.add_file();
        let lexed_cell = OnceLock::new();
        let _ = lexed_cell.set(lexed);
        let tree_cell = OnceLock::new();
        let _ = tree_cell.set(tree);
        let scope_cell = OnceLock::new();
        let _ = scope_cell.set(scope);
        let index = self.files.push(SourceFile {
            package,
            module: format!("<macro_expand_{}>", id.index()),
            text,
            lexed: lexed_cell,
            tree: tree_cell,
            scope: scope_cell,
            staging_scope: RwLock::new(None),
            visible_modules_cache: OnceLock::new(),
            exported_forms_g0: OnceLock::new(),
            exported_forms_g1: OnceLock::new(),
            scan: OnceLock::new(),
        });
        assert_eq!(index, id.index(), "synthetic macro files and their units are added together");
        stages.advance(stages.key(crate::units::UnitId::File(id), crate::units::FileStage::Imported));
        id
    }

    #[inline]
    pub fn get(&self, id: FileId) -> &SourceFile {
        self.files
            .get(id.index())
            .unwrap_or_else(|| panic!("{id} was never added"))
    }

    /// The files of `package`, in the order they were added.
    pub fn files_of(&self, package: PackageId) -> impl Iterator<Item = FileId> + '_ {
        let pkg = self
            .packages
            .get(package.index())
            .unwrap_or_else(|| panic!("{package} was never added"));
        (0..pkg.files.count()).filter_map(move |i| pkg.files.get(i).copied())
    }

    /// Every package's name, in the order they were added.
    pub fn package_names(&self) -> Vec<String> {
        (0..self.packages.count())
            .filter_map(|i| self.packages.get(i).map(|p| p.name.clone()))
            .collect()
    }

    /// The name of `package`.
    #[inline]
    pub fn package_name(&self, package: PackageId) -> &str {
        self.packages
            .get(package.index())
            .map_or("", |p| p.name.as_str())
    }

    /// The package called `name`.
    #[inline]
    pub fn package_named(&self, name: &str) -> Option<PackageId> {
        self.package_by_name.get(name).map(|p| *p)
    }

    /// The file a syntax import of `from` names: the module in its package, or relative to `from`'s submodule folder.
    pub fn resolve(&self, from: FileId, import: &SyntaxImport) -> Option<FileId> {
        match &import.package {
            None => {
                let sf = self.get(from);
                if let Some(parent) = sf.parent_module() {
                    let scoped = format!("{parent}.{}", import.module);
                    if let Some(f) = self.module(sf.package, &scoped) {
                        return Some(f);
                    }
                }
                self.module(sf.package, &import.module)
            }
            Some(name) => {
                let package = self.package_named(name)?;
                self.module(package, &import.module)
            }
        }
    }

    /// The module `name` of `package`: its file.
    #[inline]
    pub fn module(&self, package: PackageId, name: &str) -> Option<FileId> {
        self.packages
            .get(package.index())?
            .modules
            .get(name)
            .map(|f| *f)
    }

    /// True when `package` contains a module named `prefix` or any submodule under `prefix.`
    /// (e.g. `has_module_prefix(std, "core")` is true when `core.simd` exists, even without `core/mod.dk`).
    pub fn has_module_prefix(&self, package: PackageId, prefix: &str) -> bool {
        let Some(pkg) = self.packages.get(package.index()) else {
            return false;
        };
        if pkg.modules.contains_key(prefix) {
            return true;
        }
        pkg.modules.iter().any(|entry| {
            let k = entry.key().as_str();
            k.len() > prefix.len()
                && k.starts_with(prefix)
                && k.as_bytes()[prefix.len()] == b'.'
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.files.count()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn lexed(&self, id: FileId) -> &Tokens {
        self.lexed_arc(id)
    }

    /// The file's tokens, shared (what the IR context's `SourceRegistry` holds for lowered code's locations).
    #[inline]
    pub fn lexed_arc(&self, id: FileId) -> &Arc<Tokens> {
        self.get(id)
            .lexed
            .get()
            .unwrap_or_else(|| panic!("{id} is not lexed"))
    }

    /// The file's tree; it must have reached `Parsed`.
    #[inline]
    pub fn tree(&self, id: FileId) -> &Tree {
        self.get(id)
            .tree
            .get()
            .unwrap_or_else(|| panic!("{id} is not parsed"))
    }
}
