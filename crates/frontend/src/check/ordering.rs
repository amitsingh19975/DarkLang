//! Which of two candidates that both fit is the more precise, by C++'s rules (section 35).
//!
//! 1. *Partial ordering*: a candidate whose parameter pattern covers another's is the less precise one (`$T` covers
//!    `Wrap($U)`, which covers `Wrap(i64)`).
//! 2. *Subsumption*: with equal patterns, one whose conditions (`where`, bounds) are all of the other's and more is the
//!    more precise. A named predicate is opened to its body, so `Unsigned(T)` includes `Integer(T)`.
//!
//! Candidates neither rule orders stay: that is an ambiguity.

use std::collections::BTreeSet;

use smallvec::SmallVec;

use dark_lang_common::index::Index;

use super::Checker;
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::names::scope::{Lookup, lookup_fast};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::Header;

/// How deep a predicate is opened into the predicates it names.
const PREDICATE_DEPTH: u32 = 8;

impl Checker<'_> {
    /// Which of `fits` (functions that all take the `args` arguments) no other is more precise than. Two that are
    /// `apart` are not compared.
    pub(super) fn keep_most_precise(
        &self,
        fits: &[EntityId],
        args: usize,
        apart: &dyn Fn(usize, usize) -> bool,
    ) -> SmallVec<[bool; 4]> {
        let covers: Vec<Vec<bool>> = fits
            .iter()
            .map(|&general| fits.iter().map(|&special| self.covers(general, special, args)).collect())
            .collect();
        let n = fits.len();
        // `i` is strictly the more specialized when `j`'s pattern covers it and not the other way round
        let mut kept: SmallVec<[bool; 4]> =
            (0..n).map(|j| !(0..n).any(|i| i != j && !apart(i, j) && covers[j][i] && !covers[i][j])).collect();
        let conditions: Vec<BTreeSet<String>> = fits.iter().map(|&f| self.conditions(f)).collect();
        let among = kept.clone();
        for j in 0..n {
            kept[j] &= !(0..n).any(|i| {
                i != j
                    && !apart(i, j)
                    && among[i]
                    && among[j]
                    && covers[i][j]
                    && covers[j][i]
                    && conditions[i].len() > conditions[j].len()
                    && conditions[j].is_subset(&conditions[i])
            });
        }
        kept
    }

    /// The types a call matches `f` by: its parameters', as many as there are arguments.
    fn pattern_of(&self, f: EntityId, args: usize) -> Option<SmallVec<[TypeId; 4]>> {
        let Some(Header::Function(h)) = self.s.entities.header(f) else { return None };
        let mut out: SmallVec<[TypeId; 4]> = h.params.iter().take(args).map(|p| p.ty).collect();
        // a member that takes no `self` is told apart by what its `extend` is of
        if h.params.first().is_none_or(|p| p.name != self.s.common.self_)
            && let Some(x) = self.s.entities.get(f).owner
            && let Some(Header::Extension { target, .. }) = self.s.entities.header(x)
        {
            out.push(*target);
        }
        Some(out)
    }

    /// Whether every call `special` takes by pattern, `general` takes too.
    fn covers(&self, general: EntityId, special: EntityId, args: usize) -> bool {
        let (Some(p), Some(t)) = (self.pattern_of(general, args), self.pattern_of(special, args)) else {
            return false;
        };
        if p.len() != t.len() {
            return false;
        }
        let owners = [Some(general), self.s.entities.get(general).owner];
        let mut bound: SmallVec<[((EntityId, u16), CtValue); 4]> = SmallVec::new();
        p.iter().zip(&t).all(|(&p, &t)| {
            crate::types::subst::unify_over(self.s, p, t, &mut |owner, index, value| {
                if !owners.contains(&Some(owner)) {
                    return None;
                }
                match bound.iter().find(|(k, _)| *k == (owner, index)) {
                    Some((_, v)) => Some(*v == value),
                    None => {
                        bound.push(((owner, index), value));
                        Some(true)
                    }
                }
            })
        })
    }

    /// What `f` and its `extend` ask of their binders, as one condition each, with the binders named by their order.
    fn conditions(&self, f: EntityId) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let Some(Header::Function(h)) = self.s.entities.header(f) else { return out };
        let entity = *self.s.entities.get(f);
        let extension = entity.owner.and_then(|x| match self.s.entities.header(x) {
            Some(Header::Extension { where_, .. }) => Some((*self.s.entities.get(x), *where_)),
            _ => None,
        });
        // `$T`s in the order they are written: equal patterns write them in the same order
        let mut names: SmallVec<[String; 4]> = SmallVec::new();
        if let Some((x, _)) = &extension {
            self.binders_in(x.file, x.node, &mut names);
        }
        self.binders_in(entity.file, entity.node, &mut names);
        // the type of the parameter `x: $T` is one thing however it is named: `T`, or `x.Type`
        let name_of = |id| self.s.stores.identifiers().get(id).to_owned();
        let mut written: SmallVec<[(String, String); 8]> = SmallVec::new();
        for (i, p) in h.params.iter().enumerate() {
            if let Some(binder) = p.binder
                && !written.iter().any(|(n, _)| *n == name_of(binder))
            {
                written.push((name_of(binder), format!("@{i}.Type")));
            }
            written.push((name_of(p.name), format!("@{i}")));
        }
        for (i, n) in names.iter().enumerate() {
            if !written.iter().any(|(have, _)| have == n) {
                written.push((n.clone(), format!("${i}")));
            }
        }
        if let Some((x, Some(w))) = &extension {
            self.condition(x.file, *w, &written, 0, &mut out);
        }
        for &w in &h.where_ {
            self.condition(entity.file, w, &written, 0, &mut out);
        }
        // `a: some Integer`, `$T: Integer`
        for (i, p) in h.params.iter().enumerate() {
            let Some(bound) = p.bound else { continue };
            self.predicate(bound, &format!("@{i}.Type"), 0, &mut out);
        }
        out
    }

    /// The names written `$name` in the declaration `n`, in order, up to its body.
    fn binders_in(&self, file: FileId, n: NodeId, names: &mut SmallVec<[String; 4]>) {
        let tree = self.s.sources.tree(file);
        if matches!(tree.kind(n), K::Block | K::ExprBody | K::IrBody) {
            return;
        }
        if matches!(tree.kind(n), K::Binder | K::BakeBinder)
            && let Some(name) = tree.nodes(n).next()
        {
            let name = self.render(file, name, &[]);
            if !names.contains(&name) {
                names.push(name);
            }
        }
        for c in tree.nodes(n) {
            self.binders_in(file, c, names);
        }
    }

    /// The condition `n` as its parts: `a && b` is two, a named predicate is what its body says.
    fn condition(&self, file: FileId, n: NodeId, written: &[(String, String)], depth: u32, out: &mut BTreeSet<String>) {
        let tree = self.s.sources.tree(file);
        let lexed = self.s.sources.lexed(file);
        match tree.kind(n) {
            K::Paren => return self.condition(file, tree.child(n, 0), written, depth, out),
            K::Binary if tree.token(n).is_some_and(|t| lexed.get_token_text(t) == "&&") => {
                for c in tree.nodes(n) {
                    self.condition(file, c, written, depth, out);
                }
                return;
            }
            K::Call if tree.nodes(n).count() == 2 && tree.kind(tree.child(n, 0)) == K::Name => {
                if let Some(at) = tree.token(tree.child(n, 0))
                    && let Lookup::Found(found) =
                        lookup_fast(&self.s.sources, &self.s.entities, file, lexed.get_identifier(at))
                    && let [predicate] = found[..]
                {
                    let of = self.render(file, tree.child(n, 1), written);
                    return self.predicate(predicate, &of, depth, out);
                }
            }
            _ => {}
        }
        out.insert(self.render(file, n, written));
    }

    /// The predicate `p` asked of `of`: what its body says, when it is `p :: fn(T: type) -> bool = ...`.
    fn predicate(&self, p: EntityId, of: &str, depth: u32, out: &mut BTreeSet<String>) {
        if depth < PREDICATE_DEPTH
            && let Some(Header::Function(h)) = self.s.entities.header(p)
            && let [param] = &h.params[..]
            && let Some(body) = h.body
        {
            let written = [(self.s.stores.identifiers().get(param.name).to_owned(), of.to_owned())];
            return self.condition(self.s.entities.get(p).file, body, &written, depth + 1, out);
        }
        out.insert(format!("predicate {} {of}", p.value()));
    }

    /// `n` written out by its shape, so that the same condition in two places reads the same.
    fn render(&self, file: FileId, n: NodeId, written: &[(String, String)]) -> String {
        let tree = self.s.sources.tree(file);
        let word = tree.token(n).map(|t| self.s.sources.lexed(file).get_token_text(t).into_owned()).unwrap_or_default();
        let mut children = tree.nodes(n).peekable();
        if children.peek().is_none() {
            return match written.iter().find(|(name, _)| *name == word) {
                Some((_, to)) if tree.kind(n) == K::Name => to.clone(),
                _ => word,
            };
        }
        // `x.Type`
        if tree.kind(n) == K::Member
            && self.render(file, tree.child(n, 1), &[]) == "Type"
            && tree.kind(tree.child(n, 0)) == K::Name
        {
            let base = self.render(file, tree.child(n, 0), written);
            if base.starts_with('@') && !base.ends_with(".Type") {
                return format!("{base}.Type");
            }
        }
        let children: Vec<String> = children.map(|c| self.render(file, c, written)).collect();
        format!("{:?}{word}({})", tree.kind(n), children.join(","))
    }
}
