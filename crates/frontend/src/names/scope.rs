//! A module's scope (frontend-arch.md section 9, frontend-syntax.md section 6): its own names, the modules whose
//! names it sees through `use m` (a glob), and the modules/items it re-exports via `[@private] use.export`.
//! Lookup reads the file's own names first, then its globs, then automatic preludes; plain `use` imports stay
//! file-private while `use.export` (public by default, or package-private with `@private`) forwards declarations,
//! overload sets, extensions, and `fn.ident` resolvers transitively.

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use dark_lang_dil::parser::utils::closest_match;
use smallvec::SmallVec;

use crate::ids::{EntityId, FileId};
use crate::source::Sources;
use crate::units::entity::{Entities, EntityKind, Import, Visibility};

#[inline(always)]
fn name_bloom_bit(id: IdentifierId) -> u64 {
    let x = (id.value() as u32).wrapping_mul(0x9E37_79B9);
    1u64 << ((x >> 26) & 63)
}

#[derive(Default, Debug, Clone)]
pub struct Scope {
    /// Each name's entities in declaration order: one, or an overload set (functions only).
    names: FastMap<IdentifierId, SmallVec<[EntityId; 1]>>,
    /// 64-bit Bloom mask over all `IdentifierId`s in `names`, skipping `FastMap` hashing on glob-import misses.
    name_bloom: u64,
    /// The modules of its `use m` lines, in order.
    globs: Vec<FileId>,
    /// Modules re-exported via `[@private] use.export m`, with the re-export's visibility.
    reexport_globs: Vec<(FileId, Visibility)>,
    /// Selective items re-exported via `[@private] use.export m.{x}`, used for `fn.ident` forwarding.
    reexported_items: SmallVec<[(FileId, IdentifierId, Visibility); 4]>,
    /// Automatic prelude files (`core.prelude`, `std.prelude`), searched only after the file's
    /// own declarations and explicit `use` globs (so local/explicit names always shadow preludes).
    preludes: Vec<FileId>,
    /// Modules referenced via item imports (`use m.{x}`) or module aliases (`c :: use m`), precomputed for O(|imports|)
    /// extension lookup without scanning all `names`.
    imported_modules: Vec<FileId>,
    /// Explicit item imports (`use m.{x}`), used to discover imported `fn.ident` resolvers without scanning all names.
    imported_items: SmallVec<[(FileId, IdentifierId); 4]>,
    /// `fn.ident` patterned identifier resolvers declared directly in this module.
    ident_resolvers: SmallVec<[EntityId; 4]>,
    /// Its extensions, each with its members by name: found through the type they extend, not by the module's names.
    extensions: Vec<(EntityId, SmallVec<[(IdentifierId, EntityId); 4]>)>,
    /// Pre-indexed `@drop` / `@drop(.explicit)` extension methods in this file: `(ext_id, member_id, name, is_explicit)`.
    /// Empty for >95% of files, turning drop queries into an O(1) check.
    drop_members: SmallVec<[(EntityId, EntityId, IdentifierId, bool); 2]>,
    /// 64-bit Bloom mask over all member `IdentifierId`s across `extensions`, skipping modules without `name` in 1 op.
    ext_bloom: u64,
    /// True if this file has a `use @compiler(builtin)` import (so `is_builtin_path` is O(1) false in normal files).
    has_builtin: bool,
}

impl Scope {
    /// The entities the module itself declares (or imports) under `name`.
    #[inline]
    pub fn get(&self, name: IdentifierId) -> &[EntityId] {
        if self.name_bloom & name_bloom_bit(name) == 0 {
            return &[];
        }
        self.names.get(&name).map_or(&[], |e| e.as_slice())
    }

    /// Fast Bloom pre-check for whether any extension in this module might declare a member named `name`.
    #[inline(always)]
    pub fn may_have_ext_member(&self, name: IdentifierId) -> bool {
        self.ext_bloom & name_bloom_bit(name) != 0
    }

    #[inline]
    pub fn globs(&self) -> &[FileId] {
        &self.globs
    }

    #[inline]
    pub fn reexport_globs(&self) -> &[(FileId, Visibility)] {
        &self.reexport_globs
    }

    #[inline]
    pub fn reexported_items(&self) -> &[(FileId, IdentifierId, Visibility)] {
        &self.reexported_items
    }

    #[inline]
    pub fn preludes(&self) -> &[FileId] {
        &self.preludes
    }

    #[inline]
    pub fn imported_modules(&self) -> &[FileId] {
        &self.imported_modules
    }

    #[inline]
    pub fn imported_items(&self) -> &[(FileId, IdentifierId)] {
        &self.imported_items
    }

    #[inline]
    pub fn ident_resolvers(&self) -> &[EntityId] {
        &self.ident_resolvers
    }

    #[inline]
    pub fn has_builtin(&self) -> bool {
        self.has_builtin
    }

    pub fn names(&self) -> impl Iterator<Item = IdentifierId> + '_ {
        self.names.keys().copied()
    }

    pub fn entities(&self) -> impl Iterator<Item = EntityId> + '_ {
        self.names.values().flat_map(|v| v.iter().copied())
    }

    pub(crate) fn add(&mut self, name: IdentifierId, entity: EntityId) {
        self.name_bloom |= name_bloom_bit(name);
        self.names.entry(name).or_default().push(entity);
    }

    #[inline]
    pub fn extensions(&self) -> &[(EntityId, SmallVec<[(IdentifierId, EntityId); 4]>)] {
        &self.extensions
    }

    #[inline]
    pub fn drop_members(&self) -> &[(EntityId, EntityId, IdentifierId, bool)] {
        &self.drop_members
    }

    #[inline]
    pub fn has_explicit_drop(&self) -> bool {
        self.drop_members.iter().any(|&(_, _, _, is_explicit)| is_explicit)
    }

    pub(crate) fn add_drop_member(&mut self, ext: EntityId, member: EntityId, name: IdentifierId, is_explicit: bool) {
        self.drop_members.push((ext, member, name, is_explicit));
    }

    pub(crate) fn add_extension(&mut self, ext: EntityId, members: SmallVec<[(IdentifierId, EntityId); 4]>) {
        for &(name, _) in &members {
            self.ext_bloom |= name_bloom_bit(name);
        }
        self.extensions.push((ext, members));
    }

    pub(crate) fn add_glob(&mut self, module: FileId) {
        if !self.globs.contains(&module) {
            self.globs.push(module);
        }
    }

    pub(crate) fn add_reexport_glob(&mut self, module: FileId, vis: Visibility) {
        if let Some((_, existing)) = self.reexport_globs.iter_mut().find(|(m, _)| *m == module) {
            // Keep the wider visibility if re-exported twice (`Public` > `Package` > `File`).
            if vis == Visibility::Public || *existing == Visibility::File {
                *existing = vis;
            }
        } else {
            self.reexport_globs.push((module, vis));
        }
    }

    pub(crate) fn add_reexported_item(&mut self, module: FileId, item: IdentifierId, vis: Visibility) {
        if let Some((_, _, existing)) = self
            .reexported_items
            .iter_mut()
            .find(|(m, it, _)| *m == module && *it == item)
        {
            if vis == Visibility::Public || *existing == Visibility::File {
                *existing = vis;
            }
        } else {
            self.reexported_items.push((module, item, vis));
        }
    }

    pub(crate) fn add_prelude(&mut self, module: FileId) {
        if !self.preludes.contains(&module) {
            self.preludes.push(module);
        }
    }

    pub(crate) fn add_imported_module(&mut self, module: FileId) {
        if !self.imported_modules.contains(&module) {
            self.imported_modules.push(module);
        }
    }

    pub(crate) fn add_imported_item(&mut self, module: FileId, item: IdentifierId) {
        if !self.imported_items.contains(&(module, item)) {
            self.imported_items.push((module, item));
        }
    }

    pub(crate) fn add_ident_resolver(&mut self, entity: EntityId) {
        if !self.ident_resolvers.contains(&entity) {
            self.ident_resolvers.push(entity);
        }
    }

    pub(crate) fn mark_has_builtin(&mut self) {
        self.has_builtin = true;
    }

    /// Shifts every file-local `EntityId` recorded during parallel Phase-1 declaration by `base`.
    pub(crate) fn rebase(&mut self, base: i32) {
        if base == 0 {
            return;
        }
        for ids in self.names.values_mut() {
            for id in ids.iter_mut() {
                *id = EntityId::new(id.value() + base);
            }
        }
        for (ext, members) in &mut self.extensions {
            *ext = EntityId::new(ext.value() + base);
            for (_, id) in members.iter_mut() {
                *id = EntityId::new(id.value() + base);
            }
        }
        for (ext, member, _, _) in &mut self.drop_members {
            *ext = EntityId::new(ext.value() + base);
            *member = EntityId::new(member.value() + base);
        }
        for id in &mut self.ident_resolvers {
            *id = EntityId::new(id.value() + base);
        }
    }
}

/// What a name means where it is looked up.
#[derive(Debug, PartialEq, Eq)]
pub enum Lookup {
    /// Its entities, from one module: one, or an overload set. An item import stands for what it names; a module
    /// alias (`c :: use m`) or a compiler binding is the import itself.
    Found(SmallVec<[EntityId; 1]>),
    /// Several modules imported by `use m` declare it.
    Ambiguous(SmallVec<[FileId; 2]>),
    /// Nothing visible is called that; the closest name that is, if one is close.
    Missing { suggestion: Option<String> },
    /// A module it could come from isn't declared yet: wait for its `Declared` stage and look again.
    Wait(FileId),
}

/// What a module offers under a name to another module: its declarations and its `use.export` re-exports.
#[derive(Debug, PartialEq, Eq)]
pub enum Offered {
    Found(SmallVec<[EntityId; 1]>),
    /// It declares the name, but keeps it to its package or file.
    Private(Visibility),
    Missing { suggestion: Option<String> },
    /// A module along the lookup or `use.export` chain isn't declared yet: wait for its `Declared` stage.
    Wait(FileId),
}

#[inline]
fn vis_allows(vis: Visibility, same_pkg: bool) -> bool {
    match vis {
        Visibility::Public => true,
        Visibility::Package => same_pkg,
        Visibility::File => false,
    }
}

/// Expands `module` and every module it transitively re-exports (visible to `viewer`) into `out`,
/// deduplicating with cycle safety.
pub fn expand_reexports(
    sources: &Sources,
    module: FileId,
    viewer: FileId,
    out: &mut SmallVec<[FileId; 16]>,
) {
    if out.contains(&module) {
        return;
    }
    out.push(module);
    let Some(scope) = sources.get(module).scope.get() else {
        return;
    };
    let same_pkg = sources.get(module).package == sources.get(viewer).package;
    for &(target, vis) in scope.reexport_globs() {
        if vis_allows(vis, same_pkg) {
            expand_reexports(sources, target, viewer, out);
        }
    }
}

fn try_expand_reexports(
    sources: &Sources,
    module: FileId,
    viewer: FileId,
    out: &mut SmallVec<[FileId; 16]>,
) -> Result<(), FileId> {
    if out.contains(&module) {
        return Ok(());
    }
    let Some(scope) = sources.get(module).scope.get() else {
        return Err(module);
    };
    out.push(module);
    let same_pkg = sources.get(module).package == sources.get(viewer).package;
    for &(target, vis) in scope.reexport_globs() {
        if vis_allows(vis, same_pkg) {
            try_expand_reexports(sources, target, viewer, out)?;
        }
    }
    Ok(())
}

fn expand_reexports_tracked(
    sources: &Sources,
    module: FileId,
    viewer: FileId,
    out: &mut SmallVec<[FileId; 16]>,
    complete: &mut bool,
) {
    if out.contains(&module) {
        return;
    }
    out.push(module);
    let Some(scope) = sources.get(module).scope.get() else {
        *complete = false;
        return;
    };
    let same_pkg = sources.get(module).package == sources.get(viewer).package;
    for &(target, vis) in scope.reexport_globs() {
        if vis_allows(vis, same_pkg) {
            expand_reexports_tracked(sources, target, viewer, out, complete);
        }
    }
}

/// All modules visible from `from` for extension, trait, coercion, and method discovery:
/// `from` itself, its direct globs and imported modules (each expanded transitively through `use.export`),
/// and its automatic preludes (expanded transitively through `use.export`).
pub fn visible_modules(sources: &Sources, from: FileId) -> SmallVec<[FileId; 16]> {
    let sf = sources.get(from);
    if let Some(cached) = sf.visible_modules_cache.get() {
        return SmallVec::from_slice(cached);
    }
    let mut out = SmallVec::new();
    let mut complete = true;
    out.push(from);
    if let Some(scope) = sf.lookup_scope() {
        if !scope.is_final() {
            complete = false;
        }
        for &g in scope.globs() {
            expand_reexports_tracked(sources, g, from, &mut out, &mut complete);
        }
        for &m in scope.imported_modules() {
            expand_reexports_tracked(sources, m, from, &mut out, &mut complete);
        }
        for &prelude in scope.preludes() {
            expand_reexports_tracked(sources, prelude, from, &mut out, &mut complete);
            if let Some(pscope) = sources.get(prelude).scope.get() {
                for &m in pscope.globs().iter().chain(pscope.imported_modules().iter()) {
                    expand_reexports_tracked(sources, m, from, &mut out, &mut complete);
                }
            } else {
                complete = false;
            }
        }
    } else {
        complete = false;
    }
    if complete {
        let _ = sf.visible_modules_cache.set(out.as_slice().into());
    }
    out
}

/// Every `fn.ident` patterned identifier resolver visible in `from`, in scope precedence order:
/// `from`'s own declarations, explicit `use m.{x}` item imports, `use m` globs (including transitive `use.export`),
/// and preludes (including their globs and transitive `use.export`).
pub fn visible_ident_resolvers(
    sources: &Sources,
    entities: &Entities,
    from: FileId,
) -> Result<SmallVec<[EntityId; 8]>, FileId> {
    let Some(scope) = sources.get(from).lookup_scope() else {
        return Err(from);
    };
    let mut out: SmallVec<[EntityId; 8]> = SmallVec::new();
    let push_if_visible = |out: &mut SmallVec<[EntityId; 8]>, e: EntityId| {
        if entities.get(e).kind == EntityKind::Function(crate::units::entity::Flavour::Ident)
            && visible(sources, entities, e, from)
            && !out.contains(&e)
        {
            out.push(e);
        }
    };
    let push_item_imports = |sc: &Scope, out: &mut SmallVec<[EntityId; 8]>| -> Result<(), FileId> {
        for &(module, item) in sc.imported_items() {
            match offered_inner(sources, entities, module, item, from, false) {
                Offered::Found(ids) => {
                    for e in ids {
                        push_if_visible(out, e);
                    }
                }
                Offered::Wait(w) => return Err(w),
                Offered::Private(_) | Offered::Missing { .. } => {}
            }
        }
        Ok(())
    };
    let push_module_tree = |root: FileId, out: &mut SmallVec<[EntityId; 8]>| -> Result<(), FileId> {
        let mut expanded: SmallVec<[FileId; 16]> = SmallVec::new();
        try_expand_reexports(sources, root, from, &mut expanded)?;
        for m in expanded {
            let Some(mscope) = sources.get(m).scope.get() else {
                return Err(m);
            };
            for &e in mscope.ident_resolvers() {
                push_if_visible(out, e);
            }
            let same_pkg = sources.get(m).package == sources.get(from).package;
            for &(target_mod, item, vis) in mscope.reexported_items() {
                if !vis_allows(vis, same_pkg) {
                    continue;
                }
                match offered_inner(sources, entities, target_mod, item, from, false) {
                    Offered::Found(ids) => {
                        for e in ids {
                            push_if_visible(out, e);
                        }
                    }
                    Offered::Wait(w) => return Err(w),
                    Offered::Private(_) | Offered::Missing { .. } => {}
                }
            }
        }
        Ok(())
    };
    for &e in scope.ident_resolvers() {
        if !out.contains(&e) {
            out.push(e);
        }
    }
    push_item_imports(&scope, &mut out)?;
    for &module in scope.globs() {
        push_module_tree(module, &mut out)?;
    }
    for &prelude in scope.preludes() {
        let Some(pscope) = sources.get(prelude).scope.get() else {
            return Err(prelude);
        };
        for &e in pscope.ident_resolvers() {
            push_if_visible(&mut out, e);
        }
        push_item_imports(pscope, &mut out)?;
        for &module in pscope.globs() {
            push_module_tree(module, &mut out)?;
        }
    }
    Ok(out)
}

/// The name `name` in the module `from` (its own names, then its globs), computing a did-you-mean suggestion on miss.
pub fn lookup(sources: &Sources, entities: &Entities, from: FileId, name: IdentifierId) -> Lookup {
    lookup_inner(sources, entities, from, name, true)
}

/// Like [`lookup`], but skips Levenshtein did-you-mean search when the caller does not report missing-name suggestions
/// (e.g. probing whether a name is a type, module, operator, or assignable variable).
pub(crate) fn lookup_fast(sources: &Sources, entities: &Entities, from: FileId, name: IdentifierId) -> Lookup {
    lookup_inner(sources, entities, from, name, false)
}

#[inline]
fn is_affix(entities: &Entities, e: EntityId) -> bool {
    matches!(
        entities.get(e).kind,
        EntityKind::Function(
            crate::units::entity::Flavour::Suffix | crate::units::entity::Flavour::Prefix
        )
    )
}

/// Every declaration of `name` `from` sees: its own and each imported module's together, not the nearest hiding the rest.
/// What an operator's (or suffix/prefix's) overloads are: a file that adds a `+` for its type keeps the library's `+` for integers.
pub(crate) fn lookup_overloads(sources: &Sources, entities: &Entities, from: FileId, name: IdentifierId) -> Lookup {
    let Some(scope) = sources.get(from).lookup_scope() else {
        return Lookup::Wait(from);
    };
    let mut found: SmallVec<[EntityId; 4]> = SmallVec::new();
    for &e in scope.get(name) {
        match entities.get(e).kind {
            EntityKind::Import(Import::Item { from: module, item }) => {
                match offered_inner(sources, entities, module, item, from, false) {
                    Offered::Found(ids) => {
                        for id in ids {
                            if !found.contains(&id) {
                                found.push(id);
                            }
                        }
                    }
                    Offered::Wait(w) => return Lookup::Wait(w),
                    Offered::Private(_) | Offered::Missing { .. } => {}
                }
            }
            _ => {
                if !found.contains(&e) {
                    found.push(e);
                }
            }
        }
    }
    for &module in scope.globs() {
        match offered_inner(sources, entities, module, name, from, false) {
            Offered::Found(ids) => {
                for e in ids {
                    if !found.contains(&e) {
                        found.push(e);
                    }
                }
            }
            Offered::Wait(w) => return Lookup::Wait(w),
            Offered::Private(_) | Offered::Missing { .. } => {}
        }
    }
    for &prelude in scope.preludes() {
        let Some(pscope) = sources.get(prelude).scope.get() else {
            return Lookup::Wait(prelude);
        };
        let pown = pscope.get(name);
        for &e in pown {
            match entities.get(e).kind {
                EntityKind::Import(Import::Item { from: module, item }) => {
                    match offered_inner(sources, entities, module, item, from, false) {
                        Offered::Found(ids) => {
                            for id in ids {
                                if !found.contains(&id) {
                                    found.push(id);
                                }
                            }
                        }
                        Offered::Wait(w) => return Lookup::Wait(w),
                        Offered::Private(_) | Offered::Missing { .. } => {}
                    }
                }
                _ if visible(sources, entities, e, from) => {
                    if !found.contains(&e) {
                        found.push(e);
                    }
                }
                _ => {}
            }
        }
        for &module in pscope.globs() {
            match offered_inner(sources, entities, module, name, from, false) {
                Offered::Found(ids) => {
                    for id in ids {
                        if !found.contains(&id) {
                            found.push(id);
                        }
                    }
                }
                Offered::Wait(w) => return Lookup::Wait(w),
                Offered::Private(_) | Offered::Missing { .. } => {}
            }
        }
    }
    Lookup::Found(found.into_iter().collect())
}

/// Expands a file's automatic preludes into the underlying modules they import (and transitively re-export).
pub fn prelude_modules(sources: &Sources, from: FileId) -> SmallVec<[FileId; 16]> {
    let mut out = SmallVec::new();
    let Some(scope) = sources.get(from).scope.get() else {
        return out;
    };
    for &prelude in scope.preludes() {
        expand_reexports(sources, prelude, from, &mut out);
        if let Some(pscope) = sources.get(prelude).scope.get() {
            for &m in pscope.globs().iter().chain(pscope.imported_modules().iter()) {
                expand_reexports(sources, m, from, &mut out);
            }
        }
    }
    out
}

fn lookup_in_prelude(
    sources: &Sources,
    entities: &Entities,
    prelude: FileId,
    name: IdentifierId,
    from: FileId,
) -> Lookup {
    let Some(pscope) = sources.get(prelude).scope.get() else {
        return Lookup::Wait(prelude);
    };
    let own = pscope.get(name);
    if !own.is_empty() {
        let mut found = SmallVec::new();
        for &e in own {
            match entities.get(e).kind {
                EntityKind::Import(Import::Item { from: module, item }) => {
                    match offered_inner(sources, entities, module, item, from, false) {
                        Offered::Found(targets) => {
                            found.extend(targets.into_iter().filter(|&id| !is_affix(entities, id)));
                        }
                        Offered::Wait(w) => return Lookup::Wait(w),
                        Offered::Private(_) | Offered::Missing { .. } => {}
                    }
                }
                _ if visible(sources, entities, e, from) && !is_affix(entities, e) => found.push(e),
                _ => {}
            }
        }
        if !found.is_empty() {
            return Lookup::Found(found);
        }
    }
    let mut hit: Option<(FileId, SmallVec<[EntityId; 1]>)> = None;
    let mut others: SmallVec<[FileId; 2]> = SmallVec::new();
    for &module in pscope.globs() {
        match offered_inner(sources, entities, module, name, from, false) {
            Offered::Found(ids) => {
                let ids: SmallVec<[EntityId; 1]> =
                    ids.into_iter().filter(|&id| !is_affix(entities, id)).collect();
                if ids.is_empty() {
                    continue;
                }
                match &mut hit {
                    None => hit = Some((module, ids)),
                    Some((_, prev)) if ids.iter().all(|id| prev.contains(id)) => {}
                    Some((_, prev)) if prev.iter().all(|id| ids.contains(id)) => *prev = ids,
                    Some(_) => others.push(module),
                }
            }
            Offered::Wait(w) => return Lookup::Wait(w),
            Offered::Private(_) | Offered::Missing { .. } => {}
        }
    }
    match hit {
        Some((first, _)) if !others.is_empty() => {
            others.insert(0, first);
            Lookup::Ambiguous(others)
        }
        Some((_, ids)) => Lookup::Found(ids),
        None => Lookup::Missing { suggestion: None },
    }
}

fn lookup_inner(
    sources: &Sources,
    entities: &Entities,
    from: FileId,
    name: IdentifierId,
    want_suggestion: bool,
) -> Lookup {
    let Some(scope) = sources.get(from).lookup_scope() else {
        return Lookup::Wait(from);
    };
    let own = scope.get(name);
    if !own.is_empty() {
        let mut found = SmallVec::new();
        for &e in own {
            match entities.get(e).kind {
                EntityKind::Import(Import::Item { from: module, item }) => {
                    match offered_inner(sources, entities, module, item, from, false) {
                        Offered::Found(targets) => {
                            found.extend(targets.into_iter().filter(|&id| !is_affix(entities, id)));
                        }
                        Offered::Wait(w) => return Lookup::Wait(w),
                        // reported where the import is
                        Offered::Private(_) | Offered::Missing { .. } => {}
                    }
                }
                _ if !is_affix(entities, e) => found.push(e),
                _ => {}
            }
        }
        if !found.is_empty() {
            return Lookup::Found(found);
        }
    }
    let mut hit: Option<(FileId, SmallVec<[EntityId; 1]>)> = None;
    let mut others: SmallVec<[FileId; 2]> = SmallVec::new();
    for &module in scope.globs() {
        // Never compute per-glob edit-distance suggestions here: a miss in one glob is normal when
        // another glob declares the name.
        match offered_inner(sources, entities, module, name, from, false) {
            Offered::Found(ids) => {
                let ids: SmallVec<[EntityId; 1]> =
                    ids.into_iter().filter(|&id| !is_affix(entities, id)).collect();
                if ids.is_empty() {
                    continue;
                }
                match &mut hit {
                    None => hit = Some((module, ids)),
                    // Diamond re-export (e.g. `use .facade` + `use .sub`): identical/subset entity set is not ambiguous.
                    Some((_, prev)) if ids.iter().all(|id| prev.contains(id)) => {}
                    Some((_, prev)) if prev.iter().all(|id| ids.contains(id)) => *prev = ids,
                    Some(_) => others.push(module),
                }
            }
            Offered::Wait(w) => return Lookup::Wait(w),
            Offered::Private(_) | Offered::Missing { .. } => {}
        }
    }
    match hit {
        Some((first, _)) if !others.is_empty() => {
            others.insert(0, first);
            Lookup::Ambiguous(others)
        }
        Some((_, ids)) => Lookup::Found(ids),
        None => {
            // Fall back to automatic preludes (`core.prelude`, `std.prelude`) only after explicit imports.
            let mut p_hit: Option<SmallVec<[EntityId; 1]>> = None;
            let mut p_ambig: SmallVec<[FileId; 2]> = SmallVec::new();
            let mut p_first: Option<FileId> = None;
            for &prelude in scope.preludes() {
                match lookup_in_prelude(sources, entities, prelude, name, from) {
                    Lookup::Found(ids) => {
                        if p_hit.is_none() {
                            p_first = Some(prelude);
                            p_hit = Some(ids);
                        } else {
                            p_ambig.push(prelude);
                        }
                    }
                    Lookup::Ambiguous(files) => return Lookup::Ambiguous(files),
                    Lookup::Wait(w) => return Lookup::Wait(w),
                    Lookup::Missing { .. } => {}
                }
            }
            if let Some(ids) = p_hit {
                if !p_ambig.is_empty() {
                    if let Some(first) = p_first {
                        p_ambig.insert(0, first);
                    }
                    return Lookup::Ambiguous(p_ambig);
                }
                return Lookup::Found(ids);
            }
            let suggestion = if want_suggestion {
                let ids = sources.lexed(from).value_store.identifiers();
                let mut names: Vec<IdentifierId> = scope.names().collect();
                let mut seen_mods: SmallVec<[FileId; 16]> = SmallVec::new();
                for &module in scope.globs() {
                    expand_reexports(sources, module, from, &mut seen_mods);
                }
                for &prelude in scope.preludes() {
                    if let Some(pscope) = sources.get(prelude).scope.get() {
                        names.extend(pscope.names());
                        for &module in pscope.globs() {
                            expand_reexports(sources, module, from, &mut seen_mods);
                        }
                    }
                }
                for module in seen_mods {
                    if let Some(glob) = sources.get(module).scope.get() {
                        names.extend(glob.names().filter(|&n| {
                            glob.get(n)
                                .iter()
                                .any(|&e| visible(sources, entities, e, from) && !is_affix(entities, e))
                        }));
                    }
                }
                suggest(ids.get(name), names.iter().map(|&n| ids.get(n)))
            } else {
                None
            };
            Lookup::Missing { suggestion }
        }
    }
}

/// What `module` offers code in the file `to` under `name` (with a did-you-mean suggestion on miss).
pub fn offered(
    sources: &Sources,
    entities: &Entities,
    module: FileId,
    name: IdentifierId,
    to: FileId,
) -> Offered {
    offered_inner(sources, entities, module, name, to, true)
}

/// Like [`offered`], without computing did-you-mean suggestions on miss.
pub(crate) fn offered_fast(
    sources: &Sources,
    entities: &Entities,
    module: FileId,
    name: IdentifierId,
    to: FileId,
) -> Offered {
    offered_inner(sources, entities, module, name, to, false)
}

fn offered_inner(
    sources: &Sources,
    entities: &Entities,
    module: FileId,
    name: IdentifierId,
    to: FileId,
    want_suggestion: bool,
) -> Offered {
    let mut visited: SmallVec<[FileId; 8]> = SmallVec::new();
    offered_visited(sources, entities, module, name, to, want_suggestion, &mut visited)
}

fn offered_visited(
    sources: &Sources,
    entities: &Entities,
    module: FileId,
    name: IdentifierId,
    to: FileId,
    want_suggestion: bool,
    visited: &mut SmallVec<[FileId; 8]>,
) -> Offered {
    if visited.contains(&module) {
        return Offered::Missing { suggestion: None };
    }
    visited.push(module);
    let Some(scope) = sources.get(module).scope.get() else {
        return Offered::Wait(module);
    };
    let same_pkg = sources.get(module).package == sources.get(to).package;
    let mut saw_private: Option<Visibility> = None;

    // 1. Declarations and selective `use.export` / public alias items in `module`.
    let mut found: SmallVec<[EntityId; 1]> = SmallVec::new();
    let all = scope.get(name);
    if !all.is_empty() {
        for &e in all {
            let ent = entities.get(e);
            if !ent.visible_from(same_pkg) {
                if !matches!(ent.kind, EntityKind::Import(_)) || ent.visibility == Visibility::Package {
                    saw_private.get_or_insert(ent.visibility);
                }
                continue;
            }
            match ent.kind {
                EntityKind::Import(Import::Item { from: target_mod, item: target_item }) => {
                    match offered_visited(sources, entities, target_mod, target_item, to, false, visited) {
                        Offered::Found(targets) => {
                            for t in targets {
                                if !found.contains(&t) {
                                    found.push(t);
                                }
                            }
                        }
                        Offered::Wait(w) => return Offered::Wait(w),
                        Offered::Private(v) => {
                            saw_private.get_or_insert(v);
                        }
                        Offered::Missing { .. } => {}
                    }
                }
                _ => {
                    if !found.contains(&e) {
                        found.push(e);
                    }
                }
            }
        }
        // A non-overloadable declaration in `module` shadows any glob re-export of the same name.
        // Functions and operators keep merging across `reexport_globs` (e.g. `base.dk` float `+` + `use.export .int` int `+`).
        let all_overloadable = !found.is_empty()
            && found.iter().all(|&e| {
                matches!(entities.get(e).kind, EntityKind::Function(_) | EntityKind::Operator)
            });
        if !found.is_empty() && !all_overloadable {
            return Offered::Found(found);
        }
    }

    // 2. Glob re-exports (`[@private] use.export other_mod`), merging overloadable items across modules.
    if !scope.reexport_globs().is_empty() {
        for &(target_mod, vis) in scope.reexport_globs() {
            if !vis_allows(vis, same_pkg) {
                if vis == Visibility::Package {
                    let mut probe_visited = visited.clone();
                    if matches!(
                        offered_visited(sources, entities, target_mod, name, module, false, &mut probe_visited),
                        Offered::Found(_)
                    ) {
                        saw_private.get_or_insert(Visibility::Package);
                    }
                }
                continue;
            }
            match offered_visited(sources, entities, target_mod, name, to, false, visited) {
                Offered::Found(targets) => {
                    for t in targets {
                        if !found.is_empty()
                            && !matches!(entities.get(t).kind, EntityKind::Function(_) | EntityKind::Operator)
                            && found.iter().all(|&e| {
                                matches!(entities.get(e).kind, EntityKind::Function(_) | EntityKind::Operator)
                            })
                        {
                            // Own function/operator shadows non-overloadable re-export.
                            continue;
                        }
                        if !found.contains(&t) {
                            found.push(t);
                        }
                    }
                }
                Offered::Wait(w) => return Offered::Wait(w),
                Offered::Private(v) => {
                    saw_private.get_or_insert(v);
                }
                Offered::Missing { .. } => {}
            }
        }
    }

    if !found.is_empty() {
        return Offered::Found(found);
    }

    if let Some(vis) = saw_private {
        return Offered::Private(vis);
    }

    let suggestion = if want_suggestion {
        let ids = sources.lexed(module).value_store.identifiers();
        let mut mods: SmallVec<[FileId; 16]> = SmallVec::new();
        expand_reexports(sources, module, to, &mut mods);
        let mut cand_names: Vec<IdentifierId> = Vec::new();
        for m in mods {
            if let Some(mscope) = sources.get(m).scope.get() {
                let m_same_pkg = sources.get(m).package == sources.get(to).package;
                for n in mscope.names() {
                    if mscope.get(n).iter().any(|&e| entities.get(e).visible_from(m_same_pkg)) {
                        cand_names.push(n);
                    }
                }
            }
        }
        suggest(ids.get(name), cand_names.iter().map(|&n| ids.get(n)))
    } else {
        None
    };
    Offered::Missing { suggestion }
}

/// Whether code in `to` may name the entity `e` of another module.
#[inline]
fn visible(sources: &Sources, entities: &Entities, e: EntityId, to: FileId) -> bool {
    let entity = entities.get(e);
    entity.visible_from(sources.get(entity.file).package == sources.get(to).package)
}

/// The closest of `names` to `name`, if one is a few edits away: a did-you-mean.
pub fn suggest<'a>(name: &str, names: impl Iterator<Item = &'a str>) -> Option<String> {
    // a name of one or two letters is a few edits from too many others to guess
    if name.chars().count() < 3 {
        return None;
    }
    let names: Vec<&str> = names.collect();
    // about a third of the name, rounded up: a swap of two letters in a short name is two edits
    let threshold = name.chars().count().div_ceil(3).max(1);
    closest_match(name, &names, threshold).map(|(n, _)| n.to_string())
}
