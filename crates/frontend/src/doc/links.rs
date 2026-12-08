//! Scope- and overload-aware intra-doc link resolution (`` [`...`] ``).
//!
//! Resolves links in the documented item's full scope:
//! - Function parameters and generic binders (`[`dst`]`, `[`T`]`, `[`$T`]`)
//! - Declarations & imports (`[`Point`]`, `[`core.option.Option`]`, `[`m.helper`]`)
//! - Members: struct/union fields, enum variants, trait members, `extend` methods (`[`Point.distance`]`, `[`Color.red`]`)
//! - Overloads disambiguated by parameter types (`[`add(i32, i32)`]`, `[`Point.scale(f64)`]`)
//! - Trait conformances (`[`Point: Eq`]`)
//! - `fn.syntax` forms (`[`for`]`, `[`#ir`]`)

use std::collections::HashSet;

use dark_lang_common::value_store::IdentifierId;
use dark_lang_dil::parser::utils::closest_match;

use crate::ids::{EntityId, FileId};
use crate::names::scope::{Lookup, lookup};
use crate::session::Session;
use crate::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};
use crate::units::entity::{EntityKind, Import};

use super::model::{DocBlock, DocDiagnostic};

/// Resolution result for a `` [`...`] `` intra-doc link.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedLink {
    Entity(EntityId),
    OverloadSet(Vec<EntityId>),
    Param { owner: EntityId, index: usize },
    GenericParam { owner: EntityId, index: usize },
    Field { owner: EntityId, index: usize },
    Variant { owner: EntityId, index: usize },
    Conformance { ty: EntityId, trait_: EntityId, ext: EntityId },
    Form(String),
    Module(FileId),
    Unresolved { suggestions: Vec<String> },
}

impl ResolvedLink {
    pub fn is_resolved(&self) -> bool {
        !matches!(self, Self::Unresolved { .. })
    }
}

/// Resolves a single intra-doc link target `raw_target` written inside `file` (optionally attached
/// to `owner`, so its own parameters and generic binders resolve first).
pub fn resolve_link(
    session: &Session,
    file: FileId,
    owner: Option<EntityId>,
    raw_target: &str,
) -> ResolvedLink {
    let target = raw_target.trim();
    if target.is_empty() {
        return ResolvedLink::Unresolved {
            suggestions: Vec::new(),
        };
    }

    // 1. Trait conformance: `Type: Trait` (colon outside parentheses).
    if let Some((ty_part, tr_part)) = split_top_level_colon(target) {
        return resolve_conformance(session, file, ty_part.trim(), tr_part.trim());
    }

    // 2. Overload signature: `path(T1, T2)`
    let (base_path, arg_sig) = split_overload_sig(target);

    // 3. Single-segment target: check owner's parameters and generic binders first!
    if arg_sig.is_none() && !base_path.contains('.') {
        if let Some(owner_id) = owner
            && let Some(hit) = resolve_owner_param(session, owner_id, base_path)
        {
            return hit;
        }
    }

    // 4. Dotted or single path resolution.
    let segments: Vec<&str> = base_path.split('.').filter(|s| !s.is_empty()).collect();
    if segments.is_empty() {
        return ResolvedLink::Unresolved {
            suggestions: Vec::new(),
        };
    }

    if segments.len() == 1 {
        let seg = segments[0];
        if let Some(res) = resolve_single_in_file(session, file, seg, arg_sig.as_deref()) {
            return res;
        }
        // Check active syntax forms (`for`, `#ir`, etc.)
        if arg_sig.is_none() && is_known_form(session, file, seg) {
            return ResolvedLink::Form(seg.to_owned());
        }
        let suggestions = suggest_in_scope(session, file, owner, seg);
        return ResolvedLink::Unresolved { suggestions };
    }

    // Multi-segment path: try package.sub...module[.item...] (longest matching module prefix) first,
    // then scope-rooted path.
    if let Some(pkg) = session.sources.package_named(segments[0]) {
        for split in (2..=segments.len()).rev() {
            let mod_name = segments[1..split].join(".");
            if let Some(mod_file) = session.sources.module(pkg, &mod_name) {
                if split == segments.len() {
                    return ResolvedLink::Module(mod_file);
                }
                return resolve_tail_in_module(session, mod_file, &segments[split..], arg_sig.as_deref());
            }
        }
    }

    // Otherwise resolve segment 0 in `file`'s scope.
    let head_id = session.stores.identifiers().intern(segments[0]);
    match lookup(&session.sources, &session.entities, file, head_id) {
        Lookup::Found(entities) => {
            let first = follow_import(session, entities[0]);
            if let Some(e) = first {
                match session.entities.get(e).kind {
                    EntityKind::Import(Import::Module(m)) => {
                        return resolve_tail_in_module(session, m, &segments[1..], arg_sig.as_deref());
                    }
                    _ => {
                        if segments.len() == 2 {
                            return resolve_member(
                                session,
                                file,
                                e,
                                segments[1],
                                arg_sig.as_deref(),
                            );
                        }
                    }
                }
            }
        }
        _ => {}
    }

    let suggestions = suggest_in_scope(session, file, owner, segments[0]);
    ResolvedLink::Unresolved { suggestions }
}

fn resolve_tail_in_module(
    session: &Session,
    mod_file: FileId,
    tail: &[&str],
    arg_sig: Option<&[String]>,
) -> ResolvedLink {
    if tail.is_empty() {
        return ResolvedLink::Module(mod_file);
    }
    if tail.len() == 1 {
        if let Some(res) = resolve_single_in_file(session, mod_file, tail[0], arg_sig) {
            return res;
        }
        let suggestions = suggest_in_scope(session, mod_file, None, tail[0]);
        return ResolvedLink::Unresolved { suggestions };
    }
    let id = session.stores.identifiers().intern(tail[0]);
    if let Lookup::Found(list) = lookup(&session.sources, &session.entities, mod_file, id)
        && let Some(owner) = follow_import(session, list[0])
    {
        if tail.len() == 2 {
            return resolve_member(session, mod_file, owner, tail[1], arg_sig);
        }
    }
    let suggestions = suggest_in_scope(session, mod_file, None, tail[0]);
    ResolvedLink::Unresolved { suggestions }
}

fn resolve_single_in_file(
    session: &Session,
    file: FileId,
    name: &str,
    arg_sig: Option<&[String]>,
) -> Option<ResolvedLink> {
    let id = session.stores.identifiers().intern(name);
    let Lookup::Found(raw_list) = lookup(&session.sources, &session.entities, file, id) else {
        return None;
    };
    let mut resolved = Vec::new();
    for e in raw_list {
        match session.entities.get(e).kind {
            EntityKind::Import(Import::Module(m)) if arg_sig.is_none() => {
                return Some(ResolvedLink::Module(m));
            }
            _ => {
                if let Some(target) = follow_import(session, e) {
                    resolved.push(target);
                }
            }
        }
    }
    if resolved.is_empty() {
        return None;
    }
    filter_overloads(session, resolved, arg_sig)
}

fn filter_overloads(
    session: &Session,
    candidates: Vec<EntityId>,
    arg_sig: Option<&[String]>,
) -> Option<ResolvedLink> {
    let Some(want) = arg_sig else {
        return if candidates.len() == 1 {
            Some(ResolvedLink::Entity(candidates[0]))
        } else {
            Some(ResolvedLink::OverloadSet(candidates))
        };
    };
    let matched: Vec<EntityId> = candidates
        .into_iter()
        .filter(|&e| fn_matches_arg_sig(session, e, want))
        .collect();
    match matched.len() {
        0 => None,
        1 => Some(ResolvedLink::Entity(matched[0])),
        _ => Some(ResolvedLink::OverloadSet(matched)),
    }
}

fn follow_import(session: &Session, mut e: EntityId) -> Option<EntityId> {
    for _ in 0..8 {
        let ent = session.entities.get(e);
        match ent.kind {
            EntityKind::Import(Import::Item { from, item }) => {
                match crate::names::scope::offered(&session.sources, &session.entities, from, item, ent.file) {
                    crate::names::scope::Offered::Found(list) => e = *list.first()?,
                    _ => return None,
                }
            }
            EntityKind::Import(Import::Unresolved) => return None,
            _ => return Some(e),
        }
    }
    Some(e)
}

/// Checks if `name` matches a parameter or generic binder of `owner` (`fn`, `struct`, `enum`, `union`, `trait`).
fn resolve_owner_param(session: &Session, owner: EntityId, name: &str) -> Option<ResolvedLink> {
    let entity = *session.entities.get(owner);
    let tokens = session.sources.lexed(entity.file);
    let tree = session.sources.tree(entity.file);
    let clean = name.strip_prefix("$$").or_else(|| name.strip_prefix('$')).unwrap_or(name);

    let node = entity.node;
    if tree.kind(node) != K::Const {
        return None;
    }
    let val = tree.child(node, 3);
    match tree.kind(val) {
        K::Fn => {
            let params_node = tree.child(val, 1);
            let mut param_idx = 0usize;
            let mut generic_idx = 0usize;
            if matches!(tree.kind(params_node), K::Params | K::SyntaxItems) {
                for p in tree.nodes(params_node) {
                    match tree.kind(p) {
                        K::Param | K::VariadicParam | K::IrParam => {
                            let pname = param_name_text(tokens, tree, p);
                            if let Some((raw, is_binder)) = pname {
                                if raw == clean {
                                    return Some(if is_binder {
                                        ResolvedLink::GenericParam {
                                            owner,
                                            index: generic_idx,
                                        }
                                    } else {
                                        ResolvedLink::Param {
                                            owner,
                                            index: param_idx,
                                        }
                                    });
                                }
                                if is_binder {
                                    generic_idx += 1;
                                }
                            }
                            param_idx += 1;
                        }
                        K::SyntaxItem => {
                            let first = tree.child(p, 0);
                            if tree.kind(first) == K::Name
                                && let Some(tok) = tree.token(first)
                                && tokens.get_token_text(tok) == clean
                            {
                                return Some(ResolvedLink::Param {
                                    owner,
                                    index: param_idx,
                                });
                            }
                            param_idx += 1;
                        }
                        _ => {}
                    }
                }
            }
        }
        K::Struct | K::Enum | K::Union | K::Trait => {
            // Check generic binders in `Repr` (`struct($T: type)`)
            let repr = tree.child(val, 1);
            if tree.kind(repr) == K::Repr {
                let mut gidx = 0usize;
                for item in tree.nodes(repr) {
                    if let Some((raw, true)) = param_name_text(tokens, tree, item) {
                        if raw == clean {
                            return Some(ResolvedLink::GenericParam {
                                owner,
                                index: gidx,
                            });
                        }
                        gidx += 1;
                    }
                }
            }
        }
        _ => {}
    }
    None
}

/// Extracts `(name_without_dollar, is_binder)` from a `Param` / `VariadicParam` / `IrParam` / `Binder`.
fn param_name_text<'a>(tokens: &'a Tokens, tree: &Tree, node: NodeId) -> Option<(String, bool)> {
    match tree.kind(node) {
        K::Param => {
            // Slot 2 is `name | None` (may be `Name`, `Binder`, `BakeBinder`).
            let name_node = tree.child(node, 2);
            extract_ident_or_binder(tokens, tree, name_node)
        }
        K::VariadicParam => {
            // Slot 2 is `count | None` (`...[N]` / `...[$N]`), slot 3 is `name | None`.
            let name_node = tree.child(node, 3);
            extract_ident_or_binder(tokens, tree, name_node)
        }
        K::IrParam => {
            let ssa = tree.child(node, 0);
            let tok = tree.token(ssa)?;
            let text = tokens.get_token_text(tok);
            Some((text.strip_prefix('%').unwrap_or(&text).to_owned(), false))
        }
        K::Binder | K::BakeBinder => extract_ident_or_binder(tokens, tree, node),
        _ => None,
    }
}

fn extract_ident_or_binder(tokens: &Tokens, tree: &Tree, node: NodeId) -> Option<(String, bool)> {
    match tree.kind(node) {
        K::Name => {
            let tok = tree.token(node)?;
            Some((tokens.get_token_text(tok).into_owned(), false))
        }
        K::Binder | K::BakeBinder => {
            let inner = tree.nodes(node).find(|&c| tree.kind(c) == K::Name)?;
            let tok = tree.token(inner)?;
            Some((tokens.get_token_text(tok).into_owned(), true))
        }
        _ => None,
    }
}

/// Resolves `Type.member` (field, enum variant, trait item, or extension method).
fn resolve_member(
    session: &Session,
    from_file: FileId,
    owner: EntityId,
    member: &str,
    arg_sig: Option<&[String]>,
) -> ResolvedLink {
    let entity = *session.entities.get(owner);
    let tokens = session.sources.lexed(entity.file);
    let tree = session.sources.tree(entity.file);

    let mut available_names: Vec<String> = Vec::new();

    if tree.kind(entity.node) == K::Const {
        let val = tree.child(entity.node, 3);
        match tree.kind(val) {
            K::Struct | K::Union => {
                let mut fidx = 0usize;
                for c in tree.nodes(val) {
                    if matches!(tree.kind(c), K::Field | K::CtField | K::UsingField) {
                        let name_node = tree.child(c, 1);
                        if let Some((fname, _)) = extract_ident_or_binder(tokens, tree, name_node) {
                            if arg_sig.is_none() && fname == member {
                                return ResolvedLink::Field {
                                    owner,
                                    index: fidx,
                                };
                            }
                            available_names.push(fname);
                        }
                        fidx += 1;
                    }
                }
            }
            K::Enum => {
                let mut vidx = 0usize;
                for c in tree.nodes(val) {
                    if tree.kind(c) == K::Variant {
                        let name_node = tree.child(c, 1);
                        if let Some((vname, _)) = extract_ident_or_binder(tokens, tree, name_node) {
                            if arg_sig.is_none() && vname == member {
                                return ResolvedLink::Variant {
                                    owner,
                                    index: vidx,
                                };
                            }
                            available_names.push(vname);
                        }
                        vidx += 1;
                    }
                }
            }
            K::Trait => {
                let mut midx = 0usize;
                for c in tree.nodes(val) {
                    if tree.kind(c) == K::Const
                        || (tree.kind(c) == K::Var
                            && tree.kind(tree.child(c, 2)) != K::None
                            && tree.kind(tree.child(c, 3)) == K::None)
                    {
                        let name_node = tree.child(c, 1);
                        if let Some((mname, _)) = extract_ident_or_binder(tokens, tree, name_node) {
                            if arg_sig.is_none() && mname == member {
                                return ResolvedLink::Field {
                                    owner,
                                    index: midx,
                                };
                            }
                            available_names.push(mname);
                        }
                        midx += 1;
                    }
                }
            }
            _ => {}
        }
    }

    // Check `extend Owner { ... }` members across visible files (caller file, owner file, globs, imports).
    let member_id = session.stores.identifiers().intern(member);
    let owner_name = entity.name;
    let mut ext_matches = Vec::new();
    let files = visible_files(session, from_file, Some(entity.file));

    for f in files {
        let Some(scope) = session.sources.get(f).scope.get() else {
            continue;
        };
        let f_tokens = session.sources.lexed(f);
        let f_tree = session.sources.tree(f);
        for (ext_id, members) in scope.extensions() {
            if !extension_targets_name(session, f_tokens, f_tree, *ext_id, owner_name) {
                continue;
            }
            for &(mid, mem_entity) in members {
                let mstr = session.stores.identifiers().get(mid);
                available_names.push(mstr.to_owned());
                if mid == member_id {
                    ext_matches.push(mem_entity);
                }
            }
        }
    }

    if !ext_matches.is_empty()
        && let Some(res) = filter_overloads(session, ext_matches, arg_sig)
    {
        return res;
    }

    // Also check trait methods directly declared inside `Trait` body (not yet registered as separate entities).
    if let Some(tr_member) = find_trait_member_entity(session, owner, member_id) {
        return ResolvedLink::Entity(tr_member);
    }

    let refs: Vec<&str> = available_names.iter().map(|s| s.as_str()).collect();
    let suggestions = closest_match(member, &refs, 2)
        .map(|(s, _)| vec![s.to_owned()])
        .unwrap_or_default();
    ResolvedLink::Unresolved { suggestions }
}

fn find_trait_member_entity(
    session: &Session,
    trait_entity: EntityId,
    member: IdentifierId,
) -> Option<EntityId> {
    for raw in 0..session.entities.len() {
        let id = EntityId::new(raw as i32);
        let e = session.entities.get(id);
        if e.owner == Some(trait_entity) && e.name == Some(member) {
            return Some(id);
        }
    }
    None
}

fn resolve_conformance(
    session: &Session,
    from_file: FileId,
    ty_name: &str,
    trait_name: &str,
) -> ResolvedLink {
    let ty_res = resolve_link(session, from_file, None, ty_name);
    let tr_res = resolve_link(session, from_file, None, trait_name);
    let (ResolvedLink::Entity(ty_id), ResolvedLink::Entity(tr_id)) = (ty_res, tr_res) else {
        return ResolvedLink::Unresolved {
            suggestions: Vec::new(),
        };
    };

    let ty_ident = session.entities.get(ty_id).name;
    let tr_ident = session.entities.get(tr_id).name;
    let files = visible_files(session, from_file, Some(session.entities.get(ty_id).file));

    for f in files {
        let Some(scope) = session.sources.get(f).scope.get() else {
            continue;
        };
        let f_tokens = session.sources.lexed(f);
        let f_tree = session.sources.tree(f);
        for (ext_id, _) in scope.extensions() {
            if !extension_targets_name(session, f_tokens, f_tree, *ext_id, ty_ident) {
                continue;
            }
            if extension_mentions_trait(session, f_tokens, f_tree, *ext_id, tr_ident) {
                return ResolvedLink::Conformance {
                    ty: ty_id,
                    trait_: tr_id,
                    ext: *ext_id,
                };
            }
        }
    }
    ResolvedLink::Unresolved {
        suggestions: Vec::new(),
    }
}

fn extension_targets_name(
    session: &Session,
    tokens: &Tokens,
    tree: &Tree,
    ext: EntityId,
    target_name: Option<IdentifierId>,
) -> bool {
    let Some(target_name) = target_name else {
        return false;
    };
    let ext_node = session.entities.get(ext).node;
    if tree.kind(ext_node) != K::Extend {
        return false;
    }
    let target = tree.child(ext_node, 0);
    if leading_type_ident(tokens, tree, target) == Some(target_name) {
        return true;
    }
    // Blanket trait extension: `extend $I where Iterator(I) { fold :: ... }`
    if matches!(tree.kind(target), K::Binder | K::BakeBinder) {
        let where_node = tree.child(ext_node, 2);
        if tree.kind(where_node) != K::None {
            return node_mentions_call(tokens, tree, where_node, target_name);
        }
    }
    false
}

fn node_mentions_call(tokens: &Tokens, tree: &Tree, node: NodeId, want: IdentifierId) -> bool {
    if tree.kind(node) == K::Call && leading_type_ident(tokens, tree, tree.child(node, 0)) == Some(want) {
        return true;
    }
    tree.nodes(node).any(|c| node_mentions_call(tokens, tree, c, want))
}

fn extension_mentions_trait(
    session: &Session,
    tokens: &Tokens,
    tree: &Tree,
    ext: EntityId,
    trait_name: Option<IdentifierId>,
) -> bool {
    let Some(trait_name) = trait_name else {
        return false;
    };
    let ext_node = session.entities.get(ext).node;
    if tree.kind(ext_node) != K::Extend {
        return false;
    }
    let supers = tree.child(ext_node, 1);
    if tree.kind(supers) != K::Supers {
        return false;
    }
    tree.nodes(supers)
        .any(|s| leading_type_ident(tokens, tree, s) == Some(trait_name))
}

fn leading_type_ident(tokens: &Tokens, tree: &Tree, node: NodeId) -> Option<IdentifierId> {
    match tree.kind(node) {
        K::Name => {
            let tok = tree.token(node)?;
            (tokens.get_kind(tok) == Tok::Identifier).then(|| tokens.get_identifier(tok))
        }
        K::Call => leading_type_ident(tokens, tree, tree.child(node, 0)),
        K::Member => {
            let rhs = tree.child(node, 1);
            leading_type_ident(tokens, tree, rhs)
        }
        _ => None,
    }
}

/// Checks if a function entity's parameter type spellings match `want` (e.g. `["i32", "i32"]`).
fn fn_matches_arg_sig(session: &Session, entity: EntityId, want: &[String]) -> bool {
    let e = *session.entities.get(entity);
    if !matches!(e.kind, EntityKind::Function(_)) {
        return false;
    }
    let tokens = session.sources.lexed(e.file);
    let tree = session.sources.tree(e.file);
    if tree.kind(e.node) != K::Const {
        return false;
    }
    let fn_node = tree.child(e.node, 3);
    if tree.kind(fn_node) != K::Fn {
        return false;
    }
    let params_node = tree.child(fn_node, 1);
    if tree.kind(params_node) != K::Params {
        return false;
    }

    let mut actual: Vec<String> = Vec::new();
    for p in tree.nodes(params_node) {
        if tree.kind(p) != K::Param {
            continue;
        }
        // Skip implicit `self` parameter when comparing explicit overload types unless `self` was written.
        let ty_node = tree.child(p, 3);
        if tree.kind(ty_node) == K::None {
            if let Some((pname, _)) = param_name_text(tokens, tree, p)
                && pname == "self"
                && !want.first().is_some_and(|w| w == "self")
            {
                continue;
            }
            continue;
        }
        actual.push(compact_node_text(tokens, tree, ty_node));
    }
    if actual.len() != want.len() {
        return false;
    }
    actual
        .iter()
        .zip(want)
        .all(|(a, w)| normalize_sig_text(a) == normalize_sig_text(w))
}

fn compact_node_text(tokens: &Tokens, tree: &Tree, node: NodeId) -> String {
    let cn = tree.cst.node(node);
    if cn.children.is_empty() || !cn.token.is_valid() {
        return String::new();
    }
    let start = tokens.get_token_offset(cn.token.start_index()) as usize;
    let last = cn.token.end_index();
    let end = tokens.get_token_offset(last) as usize + tokens.get_token_text(last).len();
    tokens.source.as_str().get(start..end).unwrap_or("").to_owned()
}

fn normalize_sig_text(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn is_known_form(session: &Session, file: FileId, word: &str) -> bool {
    let _ = session;
    let tree = session.sources.tree(file);
    let clean = word.strip_prefix('#').unwrap_or(word);
    tree.forms
        .iter()
        .any(|f| f.name == word || f.name == clean)
}

fn visible_files(session: &Session, from: FileId, extra: Option<FileId>) -> Vec<FileId> {
    let mut out: Vec<FileId> = crate::names::scope::visible_modules(&session.sources, from).into_iter().collect();
    if let Some(e) = extra
        && !out.contains(&e)
    {
        out.push(e);
    }
    out
}

fn suggest_in_scope(
    session: &Session,
    file: FileId,
    owner: Option<EntityId>,
    query: &str,
) -> Vec<String> {
    let mut names: HashSet<String> = HashSet::new();
    if let Some(owner_id) = owner {
        let e = *session.entities.get(owner_id);
        let tokens = session.sources.lexed(e.file);
        let tree = session.sources.tree(e.file);
        if tree.kind(e.node) == K::Const {
            let val = tree.child(e.node, 3);
            if tree.kind(val) == K::Fn {
                let params = tree.child(val, 1);
                if tree.kind(params) == K::Params {
                    for p in tree.nodes(params) {
                        if let Some((pname, _)) = param_name_text(tokens, tree, p) {
                            names.insert(pname);
                        }
                    }
                }
            }
        }
    }
    for f in visible_files(session, file, None) {
        if let Some(scope) = session.sources.get(f).scope.get() {
            for id in scope.names() {
                names.insert(session.stores.identifiers().get(id).to_owned());
            }
        }
    }
    let list: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    closest_match(query, &list, 2)
        .map(|(s, _)| vec![s.to_owned()])
        .unwrap_or_default()
}

fn split_top_level_colon(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0u32;
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b':' if depth == 0 && s.as_bytes().get(i + 1) != Some(&b':') => {
                if i > 0 && s.as_bytes()[i - 1] == b':' {
                    continue;
                }
                return Some((&s[..i], &s[i + 1..]));
            }
            _ => {}
        }
    }
    None
}

fn split_overload_sig(s: &str) -> (&str, Option<Vec<String>>) {
    if !s.ends_with(')') {
        return (s, None);
    }
    let Some(open) = s.find('(') else {
        return (s, None);
    };
    let base = s[..open].trim();
    let inner = s[open + 1..s.len() - 1].trim();
    if inner.is_empty() {
        return (base, Some(Vec::new()));
    }
    let mut args = Vec::new();
    let mut depth = 0u32;
    let mut start = 0usize;
    for (i, b) in inner.bytes().enumerate() {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                args.push(inner[start..i].trim().to_owned());
                start = i + 1;
            }
            _ => {}
        }
    }
    args.push(inner[start..].trim().to_owned());
    (base, Some(args))
}

/// Validates all intra-doc links in `file` (file doc + every declaration & function param/return doc),
/// returning [`DocDiagnostic::BrokenDocLink`] for each unresolved link.
pub fn check_file_links(session: &Session, file: FileId) -> Vec<DocDiagnostic> {
    let mut diags = Vec::new();
    let mut check_block = |block: &DocBlock, owner: Option<EntityId>| {
        for link in &block.links {
            if let ResolvedLink::Unresolved { suggestions } =
                resolve_link(session, file, owner, &link.raw_target)
            {
                diags.push(DocDiagnostic::BrokenDocLink {
                    target: link.raw_target.clone(),
                    span: link.span,
                    suggestion: suggestions.into_iter().next(),
                });
            }
        }
    };

    if let Some(fdoc) = session.file_doc(file) {
        check_block(&fdoc, None);
    }

    for raw in 0..session.entities.len() {
        let eid = EntityId::new(raw as i32);
        let e = *session.entities.get(eid);
        if e.file != file || matches!(e.kind, EntityKind::Import(_) | EntityKind::Comptime | EntityKind::Instance) {
            continue;
        }
        if matches!(e.kind, EntityKind::Function(_)) {
            if let Some(fdoc) = session.fn_doc(eid) {
                if let Some(item) = &fdoc.item {
                    check_block(item, Some(eid));
                }
                for p in fdoc.params.iter().flatten() {
                    check_block(p, Some(eid));
                }
                if let Some(ret) = &fdoc.return_doc {
                    check_block(ret, Some(eid));
                }
                for rf in fdoc.return_field_docs.iter().flatten() {
                    check_block(rf, Some(eid));
                }
            }
        } else if let Some(doc) = session.entity_doc(eid) {
            check_block(&doc, Some(eid));
        }
    }

    // Also check struct/enum/union member docs.
    let tree = session.sources.tree(file);
    for raw_id in 0..tree.len() {
        let node = NodeId::new(raw_id as i32);
        if matches!(
            tree.kind(node),
            K::Field | K::CtField | K::UsingField | K::Variant
        ) && let Some(doc) = session.member_doc(file, node)
        {
            check_block(&doc, None);
        }
    }

    diags
}
