//! The Place Tree (`doc/place-tree.md`): one tree and one rule over real DIL IR, fed by `place_infer`.
//!
//! **The rule.** A write to a place needs that no other holder still in use has a loan of it, of a place above it or below it.
//!
//! **The places.**
//! - `Static` (root 0): never ends (default heap, globals, immortal allocators).
//! - `Stack` (root 1): the function's frame, ended at `func.return`.
//! - Value places (locals, parameters, blocks) with field/span sub-places indexed by `RootIndex`.
//! - Allocator places: `memory` (blocks/containers taken from it) and `cursor` (the right to hand out the next block).
//! - Child regions (`child()`): under their parent's `memory`, holding an exclusive loan on their parent's `cursor`.
//! - Task/thread handles (`tasks.rs`): holding loans on handed allocators until a dominating `join` / `await`.

#[cfg(test)]
mod model;
mod scan;
pub(crate) mod tasks;

use ahash::{AHashMap, AHashSet};
use dark_lang_adt::bit_vec::BitVector;
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        ids::{BlockId, OpId, ValueId},
        walk::ops_under,
    },
    pass::PassLoc,
    passes::ownership::{
        Checks, Dim, HoldingAt, Kind, Loans, Off, Path, Sig, index_of, module_value_order, window_dims,
    },
    report as rep,
};

pub(in crate::parser::passes) use tasks::{Scratch, check_order, scratch};

/// A node in the function's place tree.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct PlaceId(usize);

impl PlaceId {
    pub(crate) const STATIC: PlaceId = PlaceId(0);
    pub(crate) const STACK: PlaceId = PlaceId(1);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PlaceKind {
    /// Never ends (default heap, globals, immortal handles).
    Static,
    /// The current function's stack frame; ends on `func.return`.
    Stack,
    /// A value (local, parameter, or block).
    Value,
    /// An allocator's `memory` place.
    RegionMemory,
    /// An allocator's `cursor` place.
    RegionCursor,
    /// A child region opened on an allocator.
    ChildRegion,
}

pub(crate) struct PlaceNode {
    pub(crate) parent: Option<PlaceId>,
    pub(crate) _kind: PlaceKind,
}

/// A child region opened on an allocator (`child()`): under its parent's `memory`, holding a loan on its parent's `cursor`.
pub(crate) struct ChildRegion {
    pub(crate) opened: OpId,
    /// Where the child region handle is kept.
    pub(crate) slot: ValueId,
    /// The cursor places held by this child region.
    pub(crate) held_cursors: Vec<PlaceId>,
}

/// Values that hold the same loans.
pub(super) struct Group {
    pub(super) loans: Loans,
    /// In the order they were written.
    pub(super) holders: Vec<ValueId>,
}

/// Where the first step of a path goes from its memory: a field, a span of elements, or anywhere.
pub(crate) enum Key {
    /// The whole memory.
    Whole,
    Field(String),
    /// The elements from `.0` to `.1` along the first dimension (an element is a span of one).
    Span(i64, i64),
    /// An element or window that is only known at run time.
    Wild,
}

pub(crate) fn key_of(path: &Path) -> Key {
    let Some(name) = path.first() else {
        return Key::Whole;
    };
    if let Some(dims) = window_dims(name) {
        return match dims.first() {
            Some(Dim {
                offset: Some(Off { base: 0, k }),
                size: Some(n),
                stride: Some(t),
                ..
            }) if *n >= 1 && *t != 0 => {
                match (n - 1).checked_mul(*t).and_then(|d| k.checked_add(d)) {
                    Some(end) => Key::Span((*k).min(end), (*k).max(end)),
                    None => Key::Wild,
                }
            }
            _ => Key::Wild,
        };
    }
    if name.starts_with('[') {
        return match index_of(name) {
            Some(i) if !i.is_empty() => Key::Span(i[0], i[0]),
            _ => Key::Wild,
        };
    }
    Key::Field(name.clone())
}

/// The loans held of one memory, sorted by where they begin so that those an access could meet are found
/// without looking at the others. A loan that is not a field or a span of known elements is always looked at.
#[derive(Default)]
pub(super) struct RootIndex {
    pub(super) groups: Vec<Group>,
    pub(super) fields: AHashMap<String, Vec<usize>>,
    /// `(first, last, group)` by `first`, and the largest `last` up to each.
    pub(super) spans: Vec<(i64, i64, usize)>,
    pub(super) reach: Vec<i64>,
    pub(super) wild: Vec<usize>,
}

impl RootIndex {
    pub(crate) fn finish(&mut self) {
        self.spans.sort_by_key(|s| s.0);
        let mut most = i64::MIN;
        self.reach = self
            .spans
            .iter()
            .map(|s| {
                most = most.max(s.1);
                most
            })
            .collect();
    }

    /// The groups whose loans could meet an access at `path`.
    pub(crate) fn near(&self, path: &Path) -> SmallVec<[&Group; 4]> {
        let mut found: SmallVec<[usize; 4]> = SmallVec::new();
        match key_of(path) {
            Key::Whole | Key::Wild => return self.groups.iter().collect(),
            Key::Field(f) => found.extend(self.fields.get(&f).into_iter().flatten().copied()),
            Key::Span(lo, hi) => {
                let upto = self.spans.partition_point(|s| s.0 <= hi);
                for i in (0..upto).rev() {
                    if self.reach[i] < lo {
                        break;
                    }
                    if self.spans[i].1 >= lo {
                        found.push(self.spans[i].2);
                    }
                }
            }
        }
        found.extend(self.wild.iter().copied());
        found.into_iter().map(|i| &self.groups[i]).collect()
    }
}

/// The per-function place tree: places, parent links, allocator memory/cursor pairs, child regions, and root loan index.
pub(super) struct PlaceTree {
    pub(super) nodes: Vec<PlaceNode>,
    pub(super) value_nodes: AHashMap<ValueId, PlaceId>,
    /// Allocator identity (`None` = ambient context allocator) -> `(memory, cursor)`.
    pub(super) regions: AHashMap<Option<ValueId>, (PlaceId, PlaceId)>,
    /// Child regions opened in this function.
    pub(super) child_regions: Vec<ChildRegion>,
    /// For each memory value, the loans held of it, indexed by first path step.
    pub(super) by_root: AHashMap<ValueId, RootIndex>,
}

impl PlaceTree {
    pub(crate) fn new() -> Self {
        Self {
            nodes: vec![
                PlaceNode { parent: None, _kind: PlaceKind::Static },
                PlaceNode { parent: Some(PlaceId::STATIC), _kind: PlaceKind::Stack },
            ],
            value_nodes: AHashMap::new(),
            regions: AHashMap::new(),
            child_regions: Vec::new(),
            by_root: AHashMap::new(),
        }
    }

    pub(crate) fn add(&mut self, parent: Option<PlaceId>, kind: PlaceKind) -> PlaceId {
        let id = PlaceId(self.nodes.len());
        self.nodes.push(PlaceNode { parent, _kind: kind });
        id
    }

    /// Whether `place` is `above` or lies beneath `above` in the tree.
    pub(crate) fn under(&self, mut place: PlaceId, above: PlaceId) -> bool {
        loop {
            if place == above {
                return true;
            }
            match self.nodes[place.0].parent {
                Some(parent) => place = parent,
                None => return false,
            }
        }
    }

    pub(crate) fn overlaps(&self, a: PlaceId, b: PlaceId) -> bool {
        self.under(a, b) || self.under(b, a)
    }

    /// Whether `place` is rooted at `Static` (and not under `Stack`).
    pub(crate) fn is_static(&self, place: PlaceId) -> bool {
        !self.under(place, PlaceId::STACK) && self.under(place, PlaceId::STATIC)
    }

    pub(crate) fn place_of(&self, v: ValueId) -> Option<PlaceId> {
        self.value_nodes.get(&v).copied()
    }

    pub(crate) fn cursor_of(&self, id: Option<ValueId>) -> Option<PlaceId> {
        self.regions.get(&id).map(|&(_, cur)| cur)
    }

    pub(crate) fn ensure_value(&mut self, v: ValueId, parent: PlaceId) -> PlaceId {
        if let Some(&id) = self.value_nodes.get(&v) {
            return id;
        }
        let id = self.add(Some(parent), PlaceKind::Value);
        self.value_nodes.insert(v, id);
        id
    }

    /// Ensures `(memory, cursor)` places exist for an allocator identity (`None` = ambient context allocator).
    pub(crate) fn ensure_allocator(&mut self, id: Option<ValueId>, under: PlaceId) -> (PlaceId, PlaceId) {
        if let Some(&pair) = self.regions.get(&id) {
            return pair;
        }
        let mem = self.add(Some(under), PlaceKind::RegionMemory);
        let cur = self.add(Some(under), PlaceKind::RegionCursor);
        self.regions.insert(id, (mem, cur));
        (mem, cur)
    }

    /// Builds the place tree for function `f`.
    pub(super) fn build(
        c: &Checks<'_>,
        ops: &[OpId],
        kinds: &AHashMap<ValueId, Kind>,
        loans: &AHashMap<ValueId, Loans>,
    ) -> Self {
        let mut tree = Self::new();
        let module = c.module;

        // Place each value in the tree under Static (globals/immortal/borrowed) or Stack (locals/owned).
        for (&v, &kind) in kinds {
            let static_def = match module.value(v).def {
                crate::parser::ir::value::ValueDef::OpResult { op } => match module.get_string(module.op(op).name) {
                    "memref.get_global" | "llvm.mlir.addressof" => true,
                    "func.call" => c
                        .callee_op(op)
                        .is_some_and(|callee| c.says(callee, "lives_forever") || c.says(callee, "assume_shareable")),
                    _ => false,
                },
                _ => false,
            };
            let parent = if static_def || matches!(kind, Kind::Leaked) {
                PlaceId::STATIC
            } else {
                match kind {
                    Kind::Stack | Kind::Owned => PlaceId::STACK,
                    _ => PlaceId::STATIC,
                }
            };
            tree.ensure_value(v, parent);
        }

        // Index loans by root memory for fast field/span/window overlap queries.
        let mut same: AHashMap<&Loans, Vec<ValueId>> = AHashMap::new();
        for (holder, held) in loans {
            same.entry(held).or_default().push(*holder);
        }
        for (held, mut holders) in same {
            holders.sort_by_key(|v| module_value_order(module, *v));
            let mut roots: Vec<ValueId> = held.iter().map(|(_, l)| l.root).collect();
            roots.sort_by_key(|v| module_value_order(module, *v));
            roots.dedup();
            for root in roots {
                let index = tree.by_root.entry(root).or_default();
                let at = index.groups.len();
                index.groups.push(Group {
                    loans: held.clone(),
                    holders: holders.clone(),
                });
                for (_, l) in held.iter().filter(|(_, l)| l.root == root) {
                    match key_of(&l.path) {
                        Key::Field(f) => index.fields.entry(f).or_default().push(at),
                        Key::Span(lo, hi) => index.spans.push((lo, hi, at)),
                        Key::Whole | Key::Wild => index.wild.push(at),
                    }
                }
            }
        }
        tree.by_root.values_mut().for_each(RootIndex::finish);

        // Discover child regions (`opens_region`) and place each under its parent's memory, holding parent's cursor.
        for &opened in ops {
            if module.get_string(module.op(opened).name) != "func.call" {
                continue;
            }
            if !c.callee_op(opened).is_some_and(|f| c.says(f, "opens_region")) {
                continue;
            }
            let Some(&(result, _)) = module.op(opened).results.first() else { continue };
            let Some(slot) = ops.iter().find_map(|&s| {
                let d = module.op(s);
                (module.get_string(d.name) == "llvm.store" && d.operands.first()?.value == result)
                    .then(|| d.operands.get(1).map(|u| u.value))
                    .flatten()
            }) else {
                continue;
            };
            let parents: AHashSet<Option<ValueId>> =
                loans.get(&result).into_iter().flatten().map(|(_, l)| scan::memory_of(c, l.root)).collect();
            let mut held_cursors = Vec::new();
            let mut parent_mem = PlaceId::STACK;
            for &p in &parents {
                let under = match p.and_then(|v| tree.value_nodes.get(&v).copied()) {
                    Some(id) => id,
                    None => PlaceId::STACK,
                };
                let (mem, cur) = tree.ensure_allocator(p, under);
                parent_mem = mem;
                held_cursors.push(cur);
            }
            let _node = tree.add(Some(parent_mem), PlaceKind::ChildRegion);
            tree.child_regions.push(ChildRegion { opened, slot, held_cursors });
        }

        tree
    }
}

/// Runs the Place Tree checker on function `f`:
/// - local escaping closures (`E372`) and local allocator blocks (`E177`)
/// - open child regions (`E371`)
/// - return views (`E177`, `E178`)
/// - loan conflicts (`E176`)
#[allow(clippy::too_many_arguments)]
pub(in crate::parser::passes) fn check_function(
    c: &Checks<'_>,
    f: OpId,
    blocks: &[BlockId],
    kinds: &AHashMap<ValueId, Kind>,
    loans: &AHashMap<ValueId, Loans>,
    parent: &AHashMap<ValueId, ValueId>,
    origin: &AHashMap<ValueId, (PassLoc, rep::Origin)>,
    sig: &Sig,
    params: &[ValueId],
    holding_at: &HoldingAt,
    out: &mut Vec<rep::Report>,
) {
    // Fast skip `ops_under` when there are no loans/returns AND no `llvm.alloca` in the entry block.
    let entry_has_alloca = blocks.first().is_some_and(|&entry| {
        c.module
            .block_ops(entry)
            .any(|o| c.module.get_string(c.module.op(o).name) == "llvm.alloca")
    });
    if !entry_has_alloca && loans.is_empty() && sig.result_from.iter().all(Option::is_none) {
        return;
    }
    let func_ops = ops_under(c.module, f);
    if entry_has_alloca {
        scan::check_local_escapes(c, f, &func_ops, out);
    }
    scan::check_kept_globally(c, &func_ops, kinds, loans, out);
    if loans.is_empty() && sig.result_from.iter().all(Option::is_none) {
        return;
    }
    let tree = PlaceTree::build(c, &func_ops, kinds, loans);
    let stored_only: AHashSet<ValueId> = loans
        .iter()
        .filter(|(_, l)| l.iter().all(|(k, _)| k.starts_with('@')))
        .map(|(v, _)| *v)
        .collect();
    let mut holder_id: AHashMap<ValueId, usize> = AHashMap::with_capacity(loans.len());
    let mut holder_val: Vec<ValueId> = Vec::with_capacity(loans.len());
    for &v in loans.keys() {
        let idx = holder_val.len();
        holder_id.insert(v, idx);
        holder_val.push(v);
    }
    let empty_live = BitVector::with_size(holder_val.len());
    let scan = scan::PlaceScan {
        c,
        func: f,
        func_ops: &func_ops,
        tree,
        kinds,
        loans,
        parent,
        origin,
        sig,
        params,
        holding_at,
        stored_only,
        holder_id,
        holder_val,
    };
    scan.cfg(blocks, &empty_live, Some((out, true)));
}
