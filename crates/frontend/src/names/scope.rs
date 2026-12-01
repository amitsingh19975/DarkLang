//! A module's scope (frontend-arch.md section 9, frontend-syntax.md section 6): its own names, and the modules whose
//! names it sees through `use m` (a glob). A module is a file. Lookup reads the file's own names first, then its globs;
//! what a module imports is its own (there is no re-export), so a glob sees only the other module's declarations.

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

#[derive(Default, Debug)]
pub struct Scope {
    /// Each name's entities in declaration order: one, or an overload set (functions only).
    names: FastMap<IdentifierId, SmallVec<[EntityId; 1]>>,
    /// 64-bit Bloom mask over all `IdentifierId`s in `names`, skipping `FastMap` hashing on glob-import misses.
    name_bloom: u64,
    /// The modules of its `use m` lines, in order.
    globs: Vec<FileId>,
    /// Modules referenced via item imports (`use m.{x}`) or module aliases (`c :: use m`), precomputed for O(|imports|)
    /// extension lookup without scanning all `names`.
    imported_modules: Vec<FileId>,
    /// Its extensions, each with its members by name: found through the type they extend, not by the module's names.
    extensions: Vec<(EntityId, SmallVec<[(IdentifierId, EntityId); 4]>)>,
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
    pub fn imported_modules(&self) -> &[FileId] {
        &self.imported_modules
    }

    #[inline]
    pub fn has_builtin(&self) -> bool {
        self.has_builtin
    }

    pub fn names(&self) -> impl Iterator<Item = IdentifierId> + '_ {
        self.names.keys().copied()
    }

    pub(crate) fn add(&mut self, name: IdentifierId, entity: EntityId) {
        self.name_bloom |= name_bloom_bit(name);
        self.names.entry(name).or_default().push(entity);
    }

    #[inline]
    pub fn extensions(&self) -> &[(EntityId, SmallVec<[(IdentifierId, EntityId); 4]>)] {
        &self.extensions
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

    pub(crate) fn add_imported_module(&mut self, module: FileId) {
        if !self.imported_modules.contains(&module) {
            self.imported_modules.push(module);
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

/// What a module offers under a name to another module: its declarations, never its imports.
#[derive(Debug, PartialEq, Eq)]
pub enum Offered {
    Found(SmallVec<[EntityId; 1]>),
    /// It declares the name, but keeps it to its package or file.
    Private(Visibility),
    Missing { suggestion: Option<String> },
    Wait,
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

/// Every declaration of `name` `from` sees: its own and each imported module's together, not the nearest hiding the rest.
/// What an operator's overloads are: a file that adds a `+` for its type keeps the library's `+` for integers.
pub(crate) fn lookup_overloads(sources: &Sources, entities: &Entities, from: FileId, name: IdentifierId) -> Lookup {
    let Some(scope) = sources.get(from).scope.get() else {
        return Lookup::Wait(from);
    };
    let mut found: SmallVec<[EntityId; 4]> = SmallVec::new();
    match lookup_inner(sources, entities, from, name, false) {
        Lookup::Found(ids) => found.extend(ids),
        Lookup::Wait(f) => return Lookup::Wait(f),
        _ => {}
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
            Offered::Wait => return Lookup::Wait(module),
            Offered::Private(_) | Offered::Missing { .. } => {}
        }
    }
    Lookup::Found(found.into_iter().collect())
}

fn lookup_inner(
    sources: &Sources,
    entities: &Entities,
    from: FileId,
    name: IdentifierId,
    want_suggestion: bool,
) -> Lookup {
    let Some(scope) = sources.get(from).scope.get() else {
        return Lookup::Wait(from);
    };
    let own = scope.get(name);
    if !own.is_empty() {
        let mut found = SmallVec::new();
        for &e in own {
            match entities.get(e).kind {
                EntityKind::Import(Import::Item { from: module, item }) => {
                    match offered_inner(sources, entities, module, item, from, false) {
                        Offered::Found(targets) => found.extend(targets),
                        Offered::Wait => return Lookup::Wait(module),
                        // reported where the import is
                        Offered::Private(_) | Offered::Missing { .. } => {}
                    }
                }
                _ => found.push(e),
            }
        }
        return Lookup::Found(found);
    }
    let mut hit: Option<(FileId, SmallVec<[EntityId; 1]>)> = None;
    let mut others: SmallVec<[FileId; 2]> = SmallVec::new();
    for &module in scope.globs() {
        // Never compute per-glob edit-distance suggestions here: a miss in one glob is normal when
        // another glob declares the name.
        match offered_inner(sources, entities, module, name, from, false) {
            Offered::Found(ids) => match &hit {
                None => hit = Some((module, ids)),
                Some(_) => others.push(module),
            },
            Offered::Wait => return Lookup::Wait(module),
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
            let suggestion = if want_suggestion {
                let ids = sources.lexed(from).value_store.identifiers();
                let mut names: Vec<IdentifierId> = scope.names().collect();
                for &module in scope.globs() {
                    if let Some(glob) = sources.get(module).scope.get() {
                        names.extend(glob.names().filter(|&n| {
                            glob.get(n)
                                .iter()
                                .any(|&e| visible(sources, entities, e, from))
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
    let Some(scope) = sources.get(module).scope.get() else {
        return Offered::Wait;
    };
    let all = scope.get(name);
    if !all.is_empty() {
        let same_pkg = sources.get(module).package == sources.get(to).package;
        let found: SmallVec<[EntityId; 1]> = all
            .iter()
            .copied()
            .filter(|&e| entities.get(e).visible_from(same_pkg))
            .collect();
        if !found.is_empty() {
            return Offered::Found(found);
        }
        if let Some(&e) = all
            .iter()
            .find(|&&e| !matches!(entities.get(e).kind, EntityKind::Import(_)))
        {
            return Offered::Private(entities.get(e).visibility);
        }
    }
    let suggestion = if want_suggestion {
        let ids = sources.lexed(module).value_store.identifiers();
        let names = scope.names().filter(|&n| {
            scope
                .get(n)
                .iter()
                .any(|&e| visible(sources, entities, e, to))
        });
        suggest(ids.get(name), names.map(|n| ids.get(n)))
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
