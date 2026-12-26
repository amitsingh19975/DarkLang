//! Declaring a file (frontend-arch.md section 9): an entity per top-level declaration, its name in the file's scope,
//! and each `use` resolved to a module. Nothing here waits: a module's names come from its own tree, and a `use` path
//! names a module by the packages and files the session has. Whether an imported item exists is checked afterwards,
//! once the module it comes from is declared too (`DeclareTask`).
//!
//! Not declared here yet: what a `using #if` item block declares (decided by a compile-time condition, section 31),
//! declarations inside bodies (a block's scope, checked with the body) and an extension's members (its type's).

use std::collections::VecDeque;
use std::sync::Arc;

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::code_registry::DiagnosticCodeRegistry;
use dark_lang_diagnostics::consumer::Consumer;
use dark_lang_diagnostics::diag_msg;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{DuplicateName, ImportOption, LinkBlock, UnknownModule};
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

/// Pending top-level `using #if` item blocks and `#[macro]` hooks waiting for compile-time expansion.
pub struct PendingCtIfs {
    pub queue: VecDeque<NodeId>,
    pub macros: VecDeque<(EntityId, FileId, NodeId)>,
    pub first: FastMap<IdentifierId, (TokenIndex, EntityKind)>,
}

/// What declaring a file gives: its scope, the item imports to check, its declarations' compiler bindings
/// (`@compiler(Literal.default.int)`, by path), and any pending top-level `using #if` blocks to expand.
pub struct Declared {
    pub scope: Scope,
    pub checks: Vec<ImportCheck>,
    pub bindings: Vec<(String, EntityId)>,
    pub pending: Option<Box<PendingCtIfs>>,
    /// Header imports that failed, not yet reported: a library file's counts only if the program reaches the file (another
    /// target's platform module imports headers this machine does not have).
    pub failed_c: Vec<(TokenIndex, String)>,
}

/// Declares the file `file`; `make` adds an entity and gives its id; `resolve_c` materializes `use @c(...)` modules.
pub fn declare(
    sources: &Sources,
    common: &CommonIds,
    file: FileId,
    preludes: Option<&[String]>,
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
        pending_ct_ifs: VecDeque::new(),
        pending_macros: VecDeque::new(),
        resolve_c,
        failed_c: Vec::new(),
        in_test_block: false,
    };
    for item in tree.nodes(tree.root()) {
        d.item(item, &mut make);
    }
    d.runs(&mut make);
    // Attach automatic preludes (`std` internal modules always get `std.core.prelude` outside `std.core.*`;
    // user packages use `workspace.preludes` when configured, otherwise `std.core.prelude` + `std.prelude`).
    let pkg_name = sources.package_name(source.package);
    let is_std_pkg = pkg_name == "std";
    let is_core_mod = is_std_pkg && source.is_core_module();
    if is_std_pkg {
        if !is_core_mod
            && let Some(std_pkg) = sources.package_named("std")
            && let Some(core_prelude) = sources.module(std_pkg, "core.prelude")
        {
            d.scope.add_prelude(core_prelude);
        }
    } else if let Some(custom) = preludes {
        for spec in custom {
            let resolved = if let Some((pkg, rest)) = spec.split_once('.')
                && let Some(pkg_id) = sources.package_named(pkg)
            {
                sources.module(pkg_id, rest)
            } else {
                sources.module(source.package, spec)
            };
            if let Some(target) = resolved
                && target != file
            {
                d.scope.add_prelude(target);
            }
        }
    } else if let Some(std_pkg) = sources.package_named("std") {
        if let Some(core_prelude) = sources.module(std_pkg, "core.prelude") {
            d.scope.add_prelude(core_prelude);
        }
        if let Some(std_prelude) = sources.module(std_pkg, "prelude") {
            d.scope.add_prelude(std_prelude);
        }
    }
    let pending = if d.pending_ct_ifs.is_empty() && d.pending_macros.is_empty() {
        None
    } else {
        Some(Box::new(PendingCtIfs {
            queue: d.pending_ct_ifs,
            macros: d.pending_macros,
            first: d.first,
        }))
    };
    Declared {
        scope: d.scope,
        checks: d.checks,
        bindings: d.bindings,
        pending,
        failed_c: d.failed_c,
    }
}

/// Declares the items inside a chosen top-level `using #if` branch (`branch`), updating `declared` in place.
/// Any nested `using #if` blocks found inside `branch` are pushed to the front of `pending.queue` in source order.
#[allow(clippy::too_many_arguments)]
pub fn declare_branch_items(
    sources: &Sources,
    common: &CommonIds,
    file: FileId,
    branch: NodeId,
    declared: &mut Declared,
    consumer: Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    mut make: impl FnMut(Entity) -> EntityId,
    resolve_c: &mut dyn FnMut(dark_lang_clang_import::CImportSpec) -> Result<FileId, String>,
) {
    let source = sources.get(file);
    let tokens = source.lexed.get().expect("the file is lexed");
    let tree = source.tree.get().expect("the file is parsed");
    let converter = TokenDiagnosticConverter::new(tokens);
    let emitter = Emitter::with_registry(&consumer, &converter, codes);
    let pending = declared.pending.as_mut().expect("pending ct-ifs");
    let mut d = Declarer {
        sources,
        common,
        file,
        package: source.package,
        tokens,
        tree,
        emitter: &emitter,
        scope: std::mem::take(&mut declared.scope),
        first: std::mem::take(&mut pending.first),
        checks: std::mem::take(&mut declared.checks),
        bindings: std::mem::take(&mut declared.bindings),
        pending_ct_ifs: VecDeque::new(),
        pending_macros: VecDeque::new(),
        resolve_c,
        failed_c: Vec::new(),
        in_test_block: false,
    };
    for item in tree.nodes(branch) {
        d.item(item, &mut make);
    }
    declared.scope = d.scope;
    declared.checks = d.checks;
    declared.bindings = d.bindings;
    pending.first = d.first;
    declared.failed_c.append(&mut d.failed_c);
    // Prepend nested `using #if` blocks in source order so they expand before subsequent siblings.
    for nested in d.pending_ct_ifs.into_iter().rev() {
        pending.queue.push_front(nested);
    }
    for m in d.pending_macros {
        pending.macros.push_back(m);
    }
}

/// Declares top-level items generated by a `#[macro]` (`Change.add(Code)`) from synthetic file `syn_file`
/// directly into the host file's `declared` scope.
#[allow(clippy::too_many_arguments)]
pub fn declare_macro_items(
    sources: &Sources,
    common: &CommonIds,
    syn_file: FileId,
    declared: &mut Declared,
    consumer: Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    mut make: impl FnMut(Entity) -> EntityId,
    resolve_c: &mut dyn FnMut(dark_lang_clang_import::CImportSpec) -> Result<FileId, String>,
) {
    let source = sources.get(syn_file);
    let tokens = source.lexed.get().expect("macro synthetic file is lexed");
    let tree = source.tree.get().expect("macro synthetic file is parsed");
    let converter = TokenDiagnosticConverter::new(tokens);
    let emitter = Emitter::with_registry(&consumer, &converter, codes);
    let pending = declared.pending.as_mut().expect("pending macros");
    let mut d = Declarer {
        sources,
        common,
        file: syn_file,
        package: source.package,
        tokens,
        tree,
        emitter: &emitter,
        scope: std::mem::take(&mut declared.scope),
        first: std::mem::take(&mut pending.first),
        checks: std::mem::take(&mut declared.checks),
        bindings: std::mem::take(&mut declared.bindings),
        pending_ct_ifs: VecDeque::new(),
        pending_macros: VecDeque::new(),
        resolve_c,
        failed_c: Vec::new(),
        in_test_block: false,
    };
    for item in tree.nodes(tree.root()) {
        d.item(item, &mut make);
    }
    d.runs(&mut make);
    declared.scope = d.scope;
    declared.checks = d.checks;
    declared.bindings = d.bindings;
    pending.first = d.first;
    declared.failed_c.append(&mut d.failed_c);
    for m in d.pending_macros {
        pending.macros.push_back(m);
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
    pending_ct_ifs: VecDeque<NodeId>,
    pending_macros: VecDeque<(EntityId, FileId, NodeId)>,
    resolve_c: &'a mut dyn FnMut(dark_lang_clang_import::CImportSpec) -> Result<FileId, String>,
    failed_c: Vec<(TokenIndex, String)>,
    /// Inside `#[test] { ... }`.
    in_test_block: bool,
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
            // `@import(lib) { ... }`, `@export(cc = .c) { ... }`: its declarations are as written outside it
            K::Attributed if t.kind(t.child(n, 1)) == K::Block && self.link_word(t.child(n, 0)).is_some() => {
                self.link_block(n, make);
            }
            // `#[test] { ... }`: its declarations are the file's, kept to the file
            K::Attributed if t.kind(t.child(n, 1)) == K::Block => {
                let outer = std::mem::replace(&mut self.in_test_block, true);
                for item in t.nodes(t.child(n, 1)) {
                    self.item(item, make);
                }
                self.in_test_block = outer;
            }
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
                    if self.tree.kind(m) == K::Attributed
                        && self.tree.kind(self.tree.child(m, 1)) == K::Block
                        && self.link_word(self.tree.child(m, 0)).is_some()
                    {
                        self.link_error(m, "`@import` and `@export` blocks are written among a module's declarations", "write the attribute on each function of the `extend`");
                        continue;
                    }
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
                    self.computed_arguments(m, make);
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
            K::Form if t.builtin_form(n) == Some(crate::syntax::forms::BuiltinForm::CtIf) => {
                self.pending_ct_ifs.push_back(n);
            }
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

    /// `@import` or `@export`, when the attributes `attrs` have one: that of a block of declarations.
    fn link_word(&self, attrs: NodeId) -> Option<&'static str> {
        let t = self.tree;
        t.nodes(attrs).filter(|&a| t.kind(a) == K::Attr).find_map(|a| {
            let name = t.child(a, 0);
            if self.is_id(name, self.common.import) {
                Some("@import")
            } else if self.is_id(name, self.common.export) {
                Some("@export")
            } else {
                None
            }
        })
    }

    fn link_error(&self, at: NodeId, why: &str, help: &str) {
        let span = self.tree.span(at).start_index();
        let _ = self.emitter.error(span, LinkBlock::diag(why)).help(diag_msg!(val(help))).emit();
    }

    /// An `@import` or `@export` block: its attribute takes what every declaration in it shares, and it holds functions.
    fn link_block(&mut self, n: NodeId, make: &mut impl FnMut(Entity) -> EntityId) {
        let t = self.tree;
        let (attrs, block) = (t.child(n, 0), t.child(n, 1));
        let word = self.link_word(attrs).expect("a link block");
        let extern_ = word == "@import";
        let mut written = t.nodes(attrs);
        let attr = written.next().expect("its attribute");
        if t.kind(attr) != K::Attr || written.next().is_some() {
            self.link_error(attrs, "a block takes one attribute, `@import` or `@export`", "write the others on each function in it");
            return;
        }
        for (i, arg) in t.nodes(attr).skip(1).enumerate() {
            // `cc = .c`, or `.c` alone
            let cc = t.kind(arg) == K::ImplicitMember || (t.kind(arg) == K::NamedArg && self.is_id(t.child(arg, 0), self.common.cc));
            let library = extern_ && i == 0 && t.kind(arg) == K::Name;
            let naming = extern_ && t.kind(arg) == K::NamedArg && self.is_id(t.child(arg, 0), self.common.naming);
            if !cc && !library && !naming {
                if extern_ {
                    self.link_error(arg, "an `@import` block takes a library, a convention and `naming`", "a symbol's `name` is written on its function: `@import(name = \"free\")`");
                } else {
                    self.link_error(arg, "an `@export` block takes only a convention", "a symbol's name is written on its function: `@export(\"my_add\")`");
                }
            }
        }
        if extern_ && t.nodes(attr).nth(1).is_none() {
            self.link_error(attr, "an `@import` block takes a library or a convention", "write `@import(libc, .c) { ... }`");
        }
        self.computed_values(&[attr], make);
        let mut items: SmallVec<[NodeId; 16]> = SmallVec::new();
        t.each_block_item(block, &mut |item| items.push(item));
        for &item in &items {
            let is_fn = t.kind(item) == K::Const && t.kind(t.child(item, 3)) == K::Fn;
            if !is_fn {
                self.link_error(item, &format!("only functions are written in an `{word}` block"), "move this out of the block");
                continue;
            }
            if self.link_word(t.child(item, 0)).is_some_and(|w| w != word) {
                self.link_error(t.child(item, 0), "a function is imported or exported, not both", "move it out of the block");
            }
        }
        for item in t.nodes(block) {
            self.item(item, make);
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
        self.computed_arguments(n, make);
        if let Some((name, at)) = name {
            self.bind(name, at, id, kind);
        }
        if let Some(path) = self.tree.compiler_binding(self.tokens, attrs, self.common.compiler) {
            self.bindings.push((path, id));
        }
        if self.tree.kind(attrs) == K::Attrs {
            for group in self.tree.nodes(attrs) {
                if self.tree.kind(group) == K::MetaAttrs {
                    for mark in self.tree.nodes(group) {
                        self.pending_macros.push_back((id, self.file, mark));
                    }
                }
            }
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
    fn computed_arguments(&mut self, n: NodeId, make: &mut impl FnMut(Entity) -> EntityId) {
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
        self.computed_values(&attrs, make);
    }

    fn computed_values(&mut self, attrs: &[NodeId], make: &mut impl FnMut(Entity) -> EntityId) {
        let t = self.tree;
        for &attr in attrs {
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
                    // no owner: an entity's owner is an extension (its header and its `Self`), and the declaration this
                    // is written on waits on this value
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
                    self.failed_c.push((at, msg));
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
                    self.failed_c.push((at, msg));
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

    fn import_error(&self, at: TokenIndex, what: &str, help: &str) {
        self.emitter
            .error(at, ImportOption::diag(what))
            .found_at_loc(at, diag_msg!(found(what)))
            .help(diag_msg!(val(help)))
            .emit()
            .expect("emits");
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
                "swift" => dark_lang_clang_import::ClangLang::Swift,
                "python" | "py" => dark_lang_clang_import::ClangLang::Python,
                "compiler" => continue,
                _ => {
                    let at = self.tree.span(path).start_index();
                    let what = format!("there is no `@{attr_name}` import");
                    self.import_error(at, &what, "the imports are `@c`, `@cpp`, `@objc`, `@swift` and `@python`");
                    continue;
                }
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
                    return self.tree.nodes(n).map(read_str).collect();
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
                    // an option that is misspelled, or given the wrong kind of value, would silently change what is
                    // imported
                    let takes = match key {
                        "header" | "code" | "include" | "inc" | "define" | "def" | "strip" | "prefix" | "namespace"
                        | "ns" | "instantiate" | "templates" | "template" | "framework" | "frameworks" | "classes"
                        | "class" | "protocols" | "protocol" => Some(("a string or a list of them", read_strs(val_n).is_some())),
                        "lib" | "library" | "std" | "module" | "mod" => Some(("a string", read_str(val_n).is_some())),
                        "safe" => Some(("`true`, `false` or a list of names", read_bool(val_n).is_some() || read_strs(val_n).is_some())),
                        "nullable" | "exceptions" | "catch" => Some(("`true` or `false`", read_bool(val_n).is_some())),
                        _ => None,
                    };
                    if !matches!(takes, Some((_, true))) {
                        let at = self.tree.span(key_n).start_index();
                        let what = match takes {
                            Some((kind, _)) => format!("`{key}` takes {kind}"),
                            None => format!("`@{attr_name}` has no option `{key}`"),
                        };
                        let help = "the options are `include`, `define`, `lib`, `header`, `safe`, `strip`, `nullable`, `std`, \
                                    `namespace`, `instantiate`, `exceptions`, `framework`, `classes` and `module`";
                        self.import_error(at, &what, help);
                    }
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
                        "framework" | "frameworks" => {
                            if let Some(vals) = read_strs(val_n) {
                                spec.frameworks.extend(vals);
                            }
                        }
                        "classes" | "class" | "protocols" | "protocol" => {
                            if let Some(vals) = read_strs(val_n) {
                                spec.objc_classes.extend(vals);
                            }
                        }
                        "module" | "mod" => {
                            if let Some(val) = read_str(val_n) {
                                spec.swift_module = Some(val);
                            }
                        }
                        _ => {}
                    }
                } else if let Some(vals) = read_strs(arg) {
                    spec.headers.extend(vals);
                } else {
                    let at = self.tree.span(arg).start_index();
                    let what = format!("`@{attr_name}` takes strings: the headers, files or modules to import");
                    self.import_error(at, &what, "write it in quotes, such as `\"stdio.h\"`");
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

    /// The module (and item) a path names:
    /// - Relative: `.m`, `.a.b`, `.m.x`, `.a.b.x` resolved inside the current file's submodule folder
    ///   (e.g. `.base` inside `std.core.fmt` resolves to `std.core.base`, `.core.base` inside `std.io` to `std.core.base`).
    /// - Absolute: `p` (entry module `module.dk`), `p.m`, `p.a.b`, `p.m.x`, `p.a.b.x` in package `p`.
    /// `module`: the path must end at a module (a `.{ ... }` import list follows).
    fn resolve(&mut self, path: &Path, module: bool) -> (Target, String) {
        let segs = &path.segments;
        let ids = self.tokens.value_store.identifiers();
        let join_segs = |slice: &[(IdentifierId, TokenIndex)]| -> String {
            let mut out = String::new();
            for (i, &(id, _)) in slice.iter().enumerate() {
                if i > 0 {
                    out.push('.');
                }
                out.push_str(ids.get(id));
            }
            out
        };

        let package = if path.relative {
            Some(self.package)
        } else {
            segs.first()
                .and_then(|&(n, _)| self.sources.package_named(ids.get(n)))
        };

        if let Some(pkg) = package {
            if path.relative {
                let parent = self.sources.get(self.file).parent_module();
                let qualify = |rel: &str| match parent {
                    Some(p) => format!("{p}.{rel}"),
                    None => rel.to_owned(),
                };
                if !segs.is_empty() {
                    let full = qualify(&join_segs(segs));
                    if let Some(m) = self.sources.module(pkg, &full) {
                        return (Target::Module(m), self.written(path, segs.len()));
                    }
                    if !module && segs.len() >= 2 {
                        let init = qualify(&join_segs(&segs[..segs.len() - 1]));
                        if let Some(m) = self.sources.module(pkg, &init) {
                            let (item, at) = segs[segs.len() - 1];
                            return (Target::Item(m, item, at), self.written(path, segs.len() - 1));
                        }
                    }
                }
            } else if segs.len() == 1 {
                let root_mod = self
                    .sources
                    .module(pkg, "module")
                    .or_else(|| self.sources.module(pkg, "lib"))
                    .or_else(|| self.sources.module(pkg, self.sources.package_name(pkg)));
                if let Some(m) = root_mod {
                    return (Target::Module(m), self.written(path, 1));
                }
            } else {
                let full = join_segs(&segs[1..]);
                if let Some(m) = self.sources.module(pkg, &full) {
                    return (Target::Module(m), self.written(path, segs.len()));
                }
                if !module && segs.len() >= 3 {
                    let init = join_segs(&segs[1..segs.len() - 1]);
                    if let Some(m) = self.sources.module(pkg, &init) {
                        let (item, at) = segs[segs.len() - 1];
                        return (Target::Item(m, item, at), self.written(path, segs.len() - 1));
                    }
                }
            }
        }

        let at = segs.first().map_or(TokenIndex::new(0), |&(_, at)| at);
        let all = self.written(path, segs.len());
        // The closest name to the segment that is wrong: a package, or a module in the package.
        let (wrong, names): (Option<(IdentifierId, TokenIndex)>, Vec<String>) = match package {
            None if !path.relative => (segs.first().copied(), self.sources.package_names()),
            Some(p) => {
                let all_mods: Vec<String> = self
                    .sources
                    .files_of(p)
                    .map(|f| self.sources.get(f).module.clone())
                    .collect();
                if path.relative {
                    let parent = self.sources.get(self.file).parent_module();
                    let prefix = match (parent, segs.len()) {
                        (Some(par), n) if n > 1 => Some(format!("{par}.{}.", join_segs(&segs[..n - 1]))),
                        (Some(par), _) => Some(format!("{par}.")),
                        (None, n) if n > 1 => Some(format!("{}.", join_segs(&segs[..n - 1]))),
                        (None, _) => None,
                    };
                    let candidates: Vec<String> = match &prefix {
                        Some(pre) => all_mods
                            .iter()
                            .filter_map(|m| m.strip_prefix(pre).filter(|s| !s.contains('.')).map(str::to_owned))
                            .collect(),
                        None => all_mods,
                    };
                    (segs.last().copied(), candidates)
                } else if segs.len() >= 2 {
                    let mod_segs = &segs[1..];
                    if mod_segs.len() == 1 {
                        (mod_segs.first().copied(), all_mods)
                    } else {
                        let pre = format!("{}.", join_segs(&mod_segs[..mod_segs.len() - 1]));
                        let candidates: Vec<String> = all_mods
                            .iter()
                            .filter_map(|m| m.strip_prefix(&pre).filter(|s| !s.contains('.')).map(str::to_owned))
                            .collect();
                        (mod_segs.last().copied(), candidates)
                    }
                } else {
                    (None, Vec::new())
                }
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
        (Target::Unresolved, all)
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
        if self.in_test_block {
            return Visibility::File;
        }
        // `#[test]` / `#[test(...)]` functions are file-private by default so they don't need `@private`
        // and never leak into module exports or public API docs.
        if marked_test(t, self.tokens, attrs) {
            return Visibility::File;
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
        } else if id == self.common.gpu {
            Flavour::Gpu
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

/// Whether `attrs` mark a test: `#[test]` or `#[test(...)]`.
pub(crate) fn marked_test(t: &Tree, tokens: &Tokens, attrs: NodeId) -> bool {
    t.nodes(attrs).filter(|&g| t.kind(g) == K::MetaAttrs).any(|group| {
        t.nodes(group).any(|mark| {
            let path = if t.kind(mark) == K::Call { t.child(mark, 0) } else { mark };
            let tok = match t.kind(path) {
                K::Name => t.token(path),
                K::Member => t.token(t.child(path, 1)),
                _ => None,
            };
            tok.is_some_and(|tk| tokens.get_token_text(tk) == "test")
        })
    })
}
