//! Declaring a file (frontend-arch.md section 9): an entity per top-level declaration, its name in the file's scope,
//! and each `use` resolved to a module. Nothing here waits: a module's names come from its own tree, and a `use` path
//! names a module by the packages and files the session has. Whether an imported item exists is checked afterwards,
//! once the module it comes from is declared too (`DeclareTask`).
//!
//! Not declared here yet: what a `using #if` item block declares (decided by a compile-time condition, section 31),
//! declarations inside bodies (a block's scope, checked with the body) and an extension's members (its type's).

use std::sync::Arc;

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::code_registry::DiagnosticCodeRegistry;
use dark_lang_diagnostics::consumer::Consumer;
use dark_lang_diagnostics::diag_msg;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{DuplicateName, UnknownModule};
use smallvec::SmallVec;

use super::scope::{Scope, suggest};
use crate::ids::{CommonIds, EntityId, FileId, PackageId};
use crate::report::did_you_mean;
use crate::source::Sources;
use crate::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};
use crate::units::entity::{Entity, EntityKind, Flavour, Import, Visibility};

/// An item import to check once its module is declared: the entity, the item's name token, the module's path as
/// written (for messages), and the `use.export` statement start token when this item is a re-export.
pub struct ImportCheck {
    pub entity: EntityId,
    pub at: TokenIndex,
    pub module: String,
    pub reexport_at: Option<TokenIndex>,
}

/// What declaring a file gives: its scope, the item imports to check, and its declarations' compiler bindings
/// (`@compiler(Literal.default.int)`, by path).
pub struct Declared {
    pub scope: Scope,
    pub checks: Vec<ImportCheck>,
    pub bindings: Vec<(String, EntityId)>,
}

/// Declares the file `file`; `make` adds an entity and gives its id; `resolve_c` materializes `use @c(...)` modules.
pub fn declare(
    sources: &Sources,
    common: &CommonIds,
    file: FileId,
    consumer: Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    mut make: impl FnMut(Entity) -> EntityId,
    resolve_c: &mut dyn FnMut(dark_lang_clang_import::CImportSpec) -> Result<FileId, String>,
) -> Declared {
    let source = sources.get(file);
    let tokens = source.lexed.get().expect("the file is lexed");
    let tree = source.tree.get().expect("the file is parsed");
    let converter = TokenDiagnosticConverter::new(tokens);
    let emitter = Emitter::with_registry(&consumer, &converter, codes);
    let mut d = Declarer {
        sources,
        common,
        file,
        package: source.package,
        tokens,
        tree,
        emitter: &emitter,
        scope: Scope::default(),
        first: FastMap::default(),
        checks: Vec::new(),
        bindings: Vec::new(),
        resolve_c,
    };
    for item in tree.nodes(tree.root()) {
        d.item(item, &mut make);
    }
    d.runs(&mut make);
    // Attach automatic preludes (`core.prelude` for non-`core` packages, `std.prelude` for non-`core`/`std` packages).
    let pkg_name = sources.package_name(source.package);
    if pkg_name != "core" {
        if let Some(core_pkg) = sources.package_named("core")
            && let Some(prelude) = sources.module(core_pkg, "prelude")
        {
            d.scope.add_prelude(prelude);
        }
        if pkg_name != "std"
            && let Some(std_pkg) = sources.package_named("std")
            && let Some(prelude) = sources.module(std_pkg, "prelude")
        {
            d.scope.add_prelude(prelude);
        }
    }
    Declared {
        scope: d.scope,
        checks: d.checks,
        bindings: d.bindings,
    }
}

struct Declarer<'a> {
    sources: &'a Sources,
    common: &'a CommonIds,
    file: FileId,
    package: PackageId,
    tokens: &'a Tokens,
    tree: &'a Tree,
    emitter: &'a Emitter<'a, TokenIndex>,
    scope: Scope,
    /// Where each name was first declared, and its kind (functions and operators share a name with their own kind).
    first: FastMap<IdentifierId, (TokenIndex, EntityKind)>,
    checks: Vec<ImportCheck>,
    bindings: Vec<(String, EntityId)>,
    resolve_c: &'a mut dyn FnMut(dark_lang_clang_import::CImportSpec) -> Result<FileId, String>,
}

/// A `use` path: relative (`.m...`) or not, and its segments (name, token).
struct Path {
    relative: bool,
    segments: SmallVec<[(IdentifierId, TokenIndex); 4]>,
}

/// What a `use` path names.
enum Target {
    Module(FileId),
    Item(FileId, IdentifierId, TokenIndex),
    /// No module (reported).
    Unresolved,
}

impl Declarer<'_> {
    fn item(&mut self, n: NodeId, make: &mut impl FnMut(Entity) -> EntityId) {
        let t = self.tree;
        match t.kind(n) {
            K::Discard => self.item(t.child(n, 0), make),
            // (attrs | None, name, type | None, value)
            K::Const => {
                if t.kind(t.child(n, 3)) == K::Rewrite {
                    return;
                }
                let kind = self.const_kind(n);
                self.named(n, kind, make);
            }
            K::Var => self.named(n, EntityKind::Variable, make),
            K::Extend => {
                let ext = make(Entity {
                    kind: EntityKind::Extension,
                    name: None,
                    file: self.file,
                    node: n,
                    visibility: Visibility::Public,
                    owner: None,
                });
                // (target, trait | None, where | None, members...): each member an entity of its own, its type's
                let mut members = SmallVec::new();
                for raw_m in self.tree.nodes(n).skip(3) {
                    let m = if self.tree.kind(raw_m) == K::Discard {
                        self.tree.child(raw_m, 0)
                    } else {
                        raw_m
                    };
                    if !((self.tree.kind(m) == K::Const && self.tree.kind(self.tree.child(m, 3)) != K::Rewrite)
                        || (self.tree.kind(m) == K::Var
                            && self.tree.kind(self.tree.child(m, 2)) != K::None
                            && self.tree.kind(self.tree.child(m, 3)) == K::None))
                    {
                        continue;
                    }
                    let Some((name, _)) = self.ident(self.tree.child(m, 1)) else { continue };
                    let kind = if self.tree.kind(m) == K::Const {
                        self.const_kind(m)
                    } else {
                        EntityKind::Variable
                    };
                    let attrs = self.tree.child(m, 0);
                    let id = make(Entity {
                        kind,
                        name: Some(name),
                        file: self.file,
                        node: m,
                        visibility: self.visibility(attrs),
                        owner: Some(ext),
                    });
                    self.computed_arguments(m, id, make);
                    if let Some(path) = self.tree.compiler_binding(self.tokens, attrs, self.common.compiler) {
                        self.bindings.push((path, id));
                    }
                    if let Some(drop_node) = self.tree.attr_node(self.tokens, attrs, self.common.drop) {
                        let is_explicit = self
                            .tree
                            .nodes(drop_node)
                            .nth(1)
                            .is_some_and(|arg0| match self.tree.kind(arg0) {
                                K::Name => self.tree.token(arg0).is_some_and(|tok| {
                                    matches!(self.tokens.get_kind(tok), Tok::Identifier | Tok::RawIdentifier)
                                        && self.tokens.get_identifier(tok) == self.common.explicit
                                }),
                                K::ImplicitMember => self
                                    .tree
                                    .tokens(arg0)
                                    .find(|&tok| {
                                        matches!(self.tokens.get_kind(tok), Tok::Identifier | Tok::RawIdentifier)
                                    })
                                    .is_some_and(|tok| self.tokens.get_identifier(tok) == self.common.explicit),
                                _ => false,
                            });
                        self.scope.add_drop_member(ext, id, name, is_explicit);
                    }
                    if name != self.common.wildcard {
                        members.push((name, id));
                    }
                }
                self.scope.add_extension(ext, members);
            }
            K::Use => self.use_line(n, make),
            K::UseExport => self.use_export_line(n, make),
            _ => {}
        }
    }

    /// What `name :: value` declares, by its value.
    fn const_kind(&mut self, n: NodeId) -> EntityKind {
        let t = self.tree;
        let value = t.child(n, 3);
        match t.kind(value) {
            K::Fn => EntityKind::Function(self.flavour(t.child(value, 0))),
            K::Struct => EntityKind::Struct,
            K::Enum => EntityKind::Enum,
            K::Union => EntityKind::Union,
            K::Trait => EntityKind::Trait,
            K::Use => EntityKind::Import(self.alias_import(value)),
            K::Directive if self.directive_is(value, self.common.operator) => EntityKind::Operator,
            K::Directive if self.directive_is(value, self.common.library) => EntityKind::Library,
            _ => EntityKind::Constant,
        }
    }

    /// A `Const` or `Var` declaration: its entity, and its name in the scope (a path names none).
    fn named(&mut self, n: NodeId, kind: EntityKind, make: &mut impl FnMut(Entity) -> EntityId) {
        let name_node = self.tree.child(n, 1);
        let name = match self.tree.kind(name_node) {
            K::Name => self.ident(name_node).filter(|&(id, _)| id != self.common.wildcard),
            _ => None,
        };
        let attrs = self.tree.child(n, 0);
        let visibility = self.visibility(attrs);
        let id = make(Entity {
            kind,
            name: name.map(|(id, _)| id),
            file: self.file,
            node: n,
            visibility,
            owner: None,
        });
        self.computed_arguments(n, id, make);
        if let Some((name, at)) = name {
            self.bind(name, at, id, kind);
        }
        if let Some(path) = self.tree.compiler_binding(self.tokens, attrs, self.common.compiler) {
            self.bindings.push((path, id));
        }
        if let EntityKind::Import(Import::Item { .. }) = kind
            && let Some((at, module)) = self.item_of(self.tree.child(n, 3))
        {
            let reexport_at = (visibility == Visibility::Public)
                .then(|| self.tree.span(n).start_index());
            self.checks.push(ImportCheck { entity: id, at, module, reexport_at });
        }
    }

    /// The arguments of the declaration `n`'s attributes (and of its value when that is a directive, `@library(...)`) that
    /// are computed: an entity each, run at compile time when what reads it needs it (section 3).
    fn computed_arguments(&mut self, n: NodeId, owner: EntityId, make: &mut impl FnMut(Entity) -> EntityId) {
        let t = self.tree;
        let mut attrs: SmallVec<[NodeId; 4]> = SmallVec::new();
        let decl_attrs = t.child(n, 0);
        if t.kind(decl_attrs) == K::Attrs {
            attrs.extend(t.nodes(decl_attrs).filter(|&a| t.kind(a) == K::Attr));
        }
        if t.kind(n) == K::Const {
            let value = t.child(n, 3);
            if t.kind(value) == K::Directive {
                attrs.extend(t.nodes(value).flat_map(|a| t.nodes(a)).filter(|&a| t.kind(a) == K::Attr));
            }
        }
        for attr in attrs {
            let aname = t.child(attr, 0);
            if self.is_id(aname, self.common.repr)
                || self.is_id(aname, self.common.inline)
                || self.is_id(aname, self.common.cost)
                || self.is_id(aname, self.common.fact)
            {
                continue;
            }
            for arg in t.nodes(attr).skip(1).collect::<SmallVec<[NodeId; 4]>>() {
                let value = if t.kind(arg) == K::NamedArg { t.child(arg, 1) } else { arg };
                if computed(t, value) {
                    // no owner: `owner` is an extension's (its header and its `Self`), and the declaration it is written on
                    // waits on this value
                    let _ = owner;
                    make(Entity {
                        kind: EntityKind::Comptime,
                        name: None,
                        file: self.file,
                        node: value,
                        visibility: Visibility::File,
                        owner: None,
                    });
                }
            }
        }
    }

    /// Each `#run e` written in code (not in a quote, where it runs while the quote is built): `e` is computed at compile
    /// time, an entity of its own as a computed argument is (section 40).
    fn runs(&mut self, make: &mut impl FnMut(Entity) -> EntityId) {
        let t = self.tree;
        if !t.has_run || t.is_empty() {
            return;
        }
        let first = |mut n: NodeId| {
            while let Some(c) = t.nodes(n).next() {
                n = c;
            }
            n.index()
        };
        // Walk backwards in post-order: a `Quote` precedes its descendants so we skip whole quoted subtrees in one pass,
        // then emit `Comptime` entities in source (ascending) order.
        let mut found: SmallVec<[NodeId; 4]> = SmallVec::new();
        let mut i = t.len();
        while i > 0 {
            i -= 1;
            let n = NodeId::new(i as i32);
            match t.kind(n) {
                K::Quote => i = first(n),
                K::Run => found.push(t.child(n, 0)),
                _ => {}
            }
        }
        for node in found.into_iter().rev() {
            make(Entity {
                kind: EntityKind::Comptime,
                name: None,
                file: self.file,
                node,
                visibility: Visibility::File,
                owner: None,
            });
        }
    }

    /// Puts `name` in the scope, unless it is there already and the two can't share it: functions do (an overload
    /// set), and an operator's declarations (one per fixity) with the functions that overload it (`fn.op`).
    fn bind(&mut self, name: IdentifierId, at: TokenIndex, id: EntityId, kind: EntityKind) {
        let shares = |a: EntityKind, b: EntityKind| {
            matches!(a, EntityKind::Function(_) | EntityKind::Operator)
                && matches!(b, EntityKind::Function(_) | EntityKind::Operator)
        };
        if let Some(&(first_at, first)) = self.first.get(&name) {
            if !shares(first, kind) {
                let text = self.tokens.get_token_text(at);
                self.emitter
                    .error(at, DuplicateName::diag(&text))
                    .found_at_loc(at, diag_msg!(found(&text) " redeclared here"))
                    .note_at_loc(first_at, diag_msg!(code(&text) " first declared here"))
                    .emit()
                    .expect("emits");
                return;
            }
        } else {
            self.first.insert(name, (at, kind));
        }
        self.scope.add(name, id);
        match kind {
            EntityKind::Import(Import::Compiler) => self.scope.mark_has_builtin(),
            EntityKind::Import(Import::Item { from, item }) => {
                self.scope.add_imported_module(from);
                self.scope.add_imported_item(from, item);
            }
            EntityKind::Import(Import::Module(from)) => {
                self.scope.add_imported_module(from);
            }
            EntityKind::Function(Flavour::Ident) => {
                self.scope.add_ident_resolver(id);
            }
            _ => {}
        }
    }

    /// `use m` (a glob), `use m.x` and `use m.{x, y}` (items).
    fn use_line(&mut self, n: NodeId, make: &mut impl FnMut(Entity) -> EntityId) {
        let path_node = self.tree.child(n, 0);
        let list = self.tree.child(n, 1);
        self.use_resolved(path_node, list, Visibility::File, None, make);
    }

    /// `[@private] use.export m`, `use.export m.x`, and `use.export m.{x, y}`: imports locally and re-exports.
    fn use_export_line(&mut self, n: NodeId, make: &mut impl FnMut(Entity) -> EntityId) {
        let (attrs, path_node, list) = self.tree.children3(n);
        let vis = self.visibility(attrs);
        let reexport_at = (vis != Visibility::File).then(|| self.tree.span(n).start_index());
        self.use_resolved(path_node, list, vis, reexport_at, make);
    }

    fn use_resolved(
        &mut self,
        path_node: NodeId,
        list: NodeId,
        vis: Visibility,
        reexport_at: Option<TokenIndex>,
        make: &mut impl FnMut(Entity) -> EntityId,
    ) {
        if self.tree.kind(path_node) == K::Attrs
            && let Some(spec) = self.parse_c_import_attr(path_node)
        {
            match (self.resolve_c)(spec) {
                Ok(m) if self.tree.kind(list) == K::UseList => {
                    for item in self.tree.nodes(list) {
                        if let Some((name, at)) = self.ident(item) {
                            self.import_item(item, m, name, at, "@c(...)", vis, reexport_at, make);
                        }
                    }
                }
                Ok(m) => {
                    self.scope.add_glob(m);
                    if vis != Visibility::File {
                        self.scope.add_reexport_glob(m, vis);
                    }
                }
                Err(msg) => {
                    let at = self.tree.span(path_node).start_index();
                    self.emitter
                        .error(at, UnknownModule::diag(&msg))
                        .found_at_loc(at, diag_msg!(found(&msg)))
                        .emit()
                        .expect("emits");
                }
            }
            return;
        }
        let Some(path) = self.path(path_node) else {
            return;
        };
        let (target, module) = self.resolve(&path, self.tree.kind(list) == K::UseList);
        match target {
            Target::Unresolved => {}
            Target::Module(m) if self.tree.kind(list) == K::UseList => {
                for item in self.tree.nodes(list) {
                    if let Some((name, at)) = self.ident(item) {
                        self.import_item(item, m, name, at, &module, vis, reexport_at, make);
                    }
                }
            }
            Target::Module(m) => {
                self.scope.add_glob(m);
                if vis != Visibility::File {
                    self.scope.add_reexport_glob(m, vis);
                }
            }
            Target::Item(m, name, at) => {
                self.import_item(path_node, m, name, at, &module, vis, reexport_at, make);
            }
        }
    }

    fn import_item(
        &mut self,
        node: NodeId,
        from: FileId,
        item: IdentifierId,
        at: TokenIndex,
        module: &str,
        vis: Visibility,
        reexport_at: Option<TokenIndex>,
        make: &mut impl FnMut(Entity) -> EntityId,
    ) {
        let kind = EntityKind::Import(Import::Item { from, item });
        let id = make(Entity {
            kind,
            name: Some(item),
            file: self.file,
            node,
            visibility: vis,
            owner: None,
        });
        self.bind(item, at, id, kind);
        if vis != Visibility::File {
            self.scope.add_reexported_item(from, item, vis);
        }
        self.checks.push(ImportCheck {
            entity: id,
            at,
            module: module.to_string(),
            reexport_at,
        });
    }

    /// `x :: use m.y`, `c :: use m`, `b :: use @compiler(b)`, `c :: use @c("stdio.h", ...)`.
    fn alias_import(&mut self, use_: NodeId) -> Import {
        let target = self.tree.child(use_, 0);
        if self.tree.kind(target) == K::Attrs
            && let Some(spec) = self.parse_c_import_attr(target)
        {
            return match (self.resolve_c)(spec) {
                Ok(m) => Import::Module(m),
                Err(msg) => {
                    let at = self.tree.span(target).start_index();
                    self.emitter
                        .error(at, UnknownModule::diag(&msg))
                        .found_at_loc(at, diag_msg!(found(&msg)))
                        .emit()
                        .expect("emits");
                    Import::Unresolved
                }
            };
        }
        let Some(path) = self.path(target) else {
            return Import::Compiler;
        };
        match self.resolve(&path, false).0 {
            Target::Module(m) => Import::Module(m),
            Target::Item(m, item, _) => Import::Item { from: m, item },
            Target::Unresolved => Import::Unresolved,
        }
    }

    /// Parses `@c("stdio.h", "math.h", include = "...", define = "FOO=1", lib = "m", header = "...")`.
    fn parse_c_import_attr(&self, attrs: NodeId) -> Option<dark_lang_clang_import::CImportSpec> {
        let ids = self.tokens.value_store.identifiers();
        let strings = self.tokens.value_store.string_literals();
        for attr in self.tree.nodes(attrs).filter(|&a| self.tree.kind(a) == K::Attr) {
            let mut parts = self.tree.nodes(attr);
            let path = parts.next()?;
            if self.tree.kind(path) != K::Name {
                continue;
            }
            let tok = self.tree.token(path)?;
            if self.tokens.get_kind(tok) != Tok::Identifier {
                continue;
            }
            let attr_name = ids.get(self.tokens.get_identifier(tok));
            let lang = match attr_name {
                "c" => dark_lang_clang_import::ClangLang::C,
                "objc" => dark_lang_clang_import::ClangLang::ObjC,
                "cpp" => dark_lang_clang_import::ClangLang::Cpp,
                _ => continue,
            };
            let mut spec = dark_lang_clang_import::CImportSpec {
                lang,
                ..Default::default()
            };
            // Automatically search the directory of the importing `.dk` file for local headers.
            let file_path = std::path::Path::new(self.sources.get(self.file).text.id());
            if let Some(parent) = file_path.parent()
                && !parent.as_os_str().is_empty()
                && parent.exists()
            {
                spec.include_dirs.push(parent.to_string_lossy().into_owned());
            }
            let read_str = |n: NodeId| -> Option<String> {
                if self.tree.kind(n) != K::Str {
                    return None;
                }
                let t = self.tree.token(n)?;
                if self.tokens.get_kind(t) != Tok::StringLiteral {
                    return None;
                }
                Some(strings.get(self.tokens.get_string_literal(t)).to_owned())
            };
            let read_strs = |n: NodeId| -> Option<Vec<String>> {
                if let Some(s) = read_str(n) {
                    return Some(vec![s]);
                }
                if self.tree.kind(n) == K::Array {
                    let mut out = Vec::new();
                    for item in self.tree.nodes(n) {
                        if let Some(s) = read_str(item) {
                            out.push(s);
                        }
                    }
                    return Some(out);
                }
                None
            };
            let read_bool = |n: NodeId| -> Option<bool> {
                if self.tree.kind(n) != K::Bool {
                    return None;
                }
                let t = self.tree.token(n)?;
                match self.tokens.get_kind(t) {
                    Tok::TrueLiteral => Some(true),
                    Tok::FalseLiteral => Some(false),
                    _ => None,
                }
            };
            for arg in parts {
                if self.tree.kind(arg) == K::NamedArg {
                    let key_n = self.tree.child(arg, 0);
                    let val_n = self.tree.child(arg, 1);
                    let Some(kt) = self.tree.token(key_n) else { continue };
                    let key = ids.get(self.tokens.get_identifier(kt));
                    match key {
                        "header" | "code" => {
                            if let Some(vals) = read_strs(val_n) {
                                for val in vals {
                                    if let Some(ref mut cur) = spec.inline_header {
                                        cur.push('\n');
                                        cur.push_str(&val);
                                    } else {
                                        spec.inline_header = Some(val);
                                    }
                                }
                            }
                        }
                        "include" | "inc" => {
                            if let Some(vals) = read_strs(val_n) {
                                spec.include_dirs.extend(vals);
                            }
                        }
                        "define" | "def" => {
                            if let Some(vals) = read_strs(val_n) {
                                spec.defines.extend(vals);
                            }
                        }
                        "lib" | "library" => {
                            if let Some(val) = read_str(val_n) {
                                spec.library = Some(val);
                            }
                        }
                        "safe" => {
                            if let Some(b) = read_bool(val_n) {
                                spec.safe_all = b;
                            } else if let Some(vals) = read_strs(val_n) {
                                spec.safe_fns.extend(vals);
                            }
                        }
                        "strip" | "prefix" => {
                            if let Some(vals) = read_strs(val_n) {
                                spec.strip_prefixes.extend(vals);
                            }
                        }
                        "nullable" => {
                            if let Some(b) = read_bool(val_n) {
                                spec.nullable_ptrs = b;
                            }
                        }
                        "namespace" | "ns" => {
                            if let Some(vals) = read_strs(val_n) {
                                spec.namespaces.extend(vals);
                            }
                        }
                        "instantiate" | "templates" | "template" => {
                            if let Some(vals) = read_strs(val_n) {
                                spec.instantiations.extend(vals);
                            }
                        }
                        "std" => {
                            if let Some(val) = read_str(val_n) {
                                spec.std = Some(val);
                            }
                        }
                        "exceptions" | "catch" => {
                            if let Some(b) = read_bool(val_n) {
                                spec.catch_exceptions = b;
                            }
                        }
                        _ => {}
                    }
                } else if let Some(vals) = read_strs(arg) {
                    spec.headers.extend(vals);
                }
            }
            return Some(spec);
        }
        None
    }

    /// The item token and the module's path of an alias item import's `use` (`x :: use m.y`), for its check.
    fn item_of(&self, use_: NodeId) -> Option<(TokenIndex, String)> {
        let path = self.path(self.tree.child(use_, 0))?;
        let &(_, at) = path.segments.last()?;
        Some((at, self.written(&path, path.segments.len() - 1)))
    }

    /// The module (and item) a path names: `.m` and `.m.x` in this package, `p.m` and `p.m.x` in the package `p`,
    /// and `p` alone its entry module (`module.dk`). `module`: the path must end at a module (a `use` list follows).
    fn resolve(&mut self, path: &Path, module: bool) -> (Target, String) {
        let segs = &path.segments;
        let ids = self.tokens.value_store.identifiers();
        // how many segments name the module: the rest, at most one, is an item
        let (package, module_name, used) = if path.relative {
            (Some(self.package), segs.first().map(|&(n, _)| ids.get(n)), 1)
        } else {
            let package = segs
                .first()
                .and_then(|&(n, _)| self.sources.package_named(ids.get(n)));
            match segs.get(1) {
                Some(&(n, _)) => (package, Some(ids.get(n)), 2),
                None => (package, Some("module"), 1),
            }
        };
        let found = package
            .zip(module_name)
            .and_then(|(p, m)| self.sources.module(p, m));
        let rest = segs.len().saturating_sub(used);
        let written = self.written(path, used.min(segs.len()));
        match found {
            Some(m) if rest == 0 => (Target::Module(m), written),
            Some(m) if rest == 1 && !module => {
                let (item, at) = segs[used];
                (Target::Item(m, item, at), written)
            }
            _ => {
                let at = segs.first().map_or(TokenIndex::new(0), |&(_, at)| at);
                let all = self.written(path, segs.len());
                // the closest name to the segment that is wrong: a package, or a module of the package
                let (wrong, names): (Option<(IdentifierId, TokenIndex)>, Vec<String>) = match (package, found) {
                    (None, _) if !path.relative => (segs.first().copied(), self.sources.package_names()),
                    (Some(p), None) => {
                        let modules = self.sources.files_of(p).map(|f| self.sources.get(f).module.clone()).collect();
                        (segs.get(used - 1).copied().filter(|_| used <= segs.len() && (path.relative || used == 2)), modules)
                    }
                    _ => (None, Vec::new()),
                };
                let last_at = segs.last().map_or(at, |&(_, t)| t);
                let span_len = crate::report::single_line_len(self.tokens, at, last_at);
                let b = crate::report::with_primary_label(
                    self.emitter.error(at, UnknownModule::diag(&all)),
                    at,
                    span_len,
                    diag_msg!("module " found(&all) " not found"),
                );
                let b = match wrong {
                    Some((name, wrong_at)) => {
                        let suggestion = suggest(ids.get(name), names.iter().map(String::as_str));
                        did_you_mean(b, self.tokens, wrong_at, suggestion.as_deref())
                    }
                    None => b,
                };
                b.emit().expect("emits");
                (Target::Unresolved, written)
            }
        }
    }

    /// The path's first `n` segments as written (`.str`, `core.base`).
    fn written(&self, path: &Path, n: usize) -> String {
        let ids = self.tokens.value_store.identifiers();
        let mut out = String::new();
        if path.relative {
            out.push('.');
        }
        for (i, &(s, _)) in path.segments[..n].iter().enumerate() {
            if i > 0 {
                out.push('.');
            }
            out.push_str(ids.get(s));
        }
        out
    }

    /// A `use` path's segments: `Name`, `ImplicitMember` (`.m`), or `Member`s of them; None for `@compiler(...)`.
    fn path(&self, n: NodeId) -> Option<Path> {
        let t = self.tree;
        match t.kind(n) {
            K::Name => Some(Path {
                relative: false,
                segments: smallvec::smallvec![self.ident(n)?],
            }),
            K::ImplicitMember => {
                let at = t.tokens(n).find(|&tok| self.tokens.get_kind(tok) == Tok::Identifier)?;
                Some(Path {
                    relative: true,
                    segments: smallvec::smallvec![(self.tokens.get_identifier(at), at)],
                })
            }
            K::Member => {
                let mut path = self.path(t.child(n, 0))?;
                path.segments.push(self.ident(t.child(n, 1))?);
                Some(path)
            }
            _ => None,
        }
    }

    /// A `Name` leaf's identifier and token (a raw identifier's and an operator's too).
    #[inline]
    fn ident(&self, n: NodeId) -> Option<(IdentifierId, TokenIndex)> {
        let at = self.tree.token(n)?;
        matches!(
            self.tokens.get_kind(at),
            Tok::Identifier | Tok::RawIdentifier | Tok::Operator
        )
        .then(|| (self.tokens.get_identifier(at), at))
    }

    /// `@private` (its package) and `@private(file)` (its file) among a declaration's attributes.
    fn visibility(&self, attrs: NodeId) -> Visibility {
        let t = self.tree;
        if t.kind(attrs) != K::Attrs {
            return Visibility::Public;
        }
        for attr in t.nodes(attrs).filter(|&a| t.kind(a) == K::Attr) {
            let mut parts = t.nodes(attr);
            let Some(path) = parts.next() else { continue };
            if !self.is_id(path, self.common.private) {
                continue;
            }
            return match parts.next() {
                Some(arg) if self.is_id(arg, self.common.file) => Visibility::File,
                _ => Visibility::Package,
            };
        }
        Visibility::Public
    }

    /// `fn`'s variant: `fn.ir`, `fn.syntax`, `fn.op` (and its sub-flavours), `fn.trait`, `fn.suffix`, `fn.prefix`, `fn.ident`.
    fn flavour(&self, variant: NodeId) -> Flavour {
        let t = self.tree;
        if t.kind(variant) != K::Member {
            return Flavour::Plain;
        }
        let Some(first) = t.nodes(variant).next() else {
            return Flavour::Plain;
        };
        let Some((id, _)) = self.ident(first) else {
            return Flavour::Plain;
        };
        if id == self.common.ir {
            Flavour::Ir
        } else if id == self.common.syntax {
            Flavour::Syntax
        } else if id == self.common.op {
            Flavour::Op
        } else if id == self.common.trait_ {
            Flavour::Trait
        } else if id == self.common.suffix {
            Flavour::Suffix
        } else if id == self.common.prefix {
            Flavour::Prefix
        } else if id == self.common.ident {
            Flavour::Ident
        } else {
            Flavour::Plain
        }
    }

    /// A value directive (`@operator(...)`) whose attribute is `word`.
    fn directive_is(&self, directive: NodeId, word: IdentifierId) -> bool {
        let t = self.tree;
        t.nodes(directive)
            .flat_map(|attrs| t.nodes(attrs))
            .filter(|&a| t.kind(a) == K::Attr)
            .any(|a| t.nodes(a).next().is_some_and(|path| self.is_id(path, word)))
    }

    #[inline]
    fn is_id(&self, n: NodeId, id: IdentifierId) -> bool {
        self.tree.kind(n) == K::Name && self.ident(n).is_some_and(|(found, _)| found == id)
    }
}

/// Whether an attribute's argument is computed: it holds a call or an operator (a literal, a name, `.member` or a path is
/// read as it is written).
fn computed(t: &crate::syntax::Tree, n: NodeId) -> bool {
    match t.kind(n) {
        K::Call | K::Binary | K::Prefix | K::Interp | K::Form | K::Block | K::Index => true,
        K::Paren => computed(t, t.child(n, 0)),
        _ => false,
    }
}
