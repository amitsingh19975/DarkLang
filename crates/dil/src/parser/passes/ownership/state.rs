use super::*;

/// What a use does to a value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    /// Only has to be there.
    Touch,
    Read,
    Write,
    /// Read, then written.
    Update,
    Consume,
    /// Consumed by `memref.dealloc`, which wants an owner.
    Free,
    /// Handed on by a branch: an owned value moves, the others go along.
    Pass,
    /// Leaves the function (returned without being owned by the caller).
    Escape,
}

/// Where and how a value was consumed: shown at the later use, like Rust's "value moved here".
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Moved {
    pub(super) op: OpId,
    pub(super) index: Option<usize>,
    pub(super) action: rep::Action,
}

#[derive(Clone, Default, PartialEq, Eq)]
pub(super) struct State {
    /// May have been consumed.
    pub(super) moved: AHashMap<ValueId, Moved>,
    /// May still be owned.
    pub(super) live: AHashSet<ValueId>,
    /// May not have been written (`{out}`).
    pub(super) uninit: AHashSet<ValueId>,
    /// Leaves moved out of a struct (`struct.extract {own}`), by the struct and the path.
    pub(super) taken: AHashMap<(ValueId, String), Moved>,
    /// The slots of memory this function allocated that may hold an owned buffer, by the memory and the
    /// path of the field (`""` for the memory itself), with where the buffer was stored.
    pub(super) slots: AHashMap<(ValueId, String), Moved>,
    /// The slots that may hold nothing: empty from the allocation, or since the buffer was moved out.
    pub(super) maybe_empty: AHashSet<(ValueId, String)>,
    /// The slots (of an array) known to hold a view that is not owned: not empty, not full.
    pub(super) viewed: AHashSet<(ValueId, String)>,
    /// The loans of the views that may already have been stored in memory: until one is, the memory holds none.
    /// Wrapped in `Rc` so snapshotting into `HoldingAt` on every op is O(1) with zero cloning.
    pub(super) holding: std::rc::Rc<AHashMap<ValueId, Vec<Loan>>>,
    /// Per-field breakdown of `holding` for local `llvm.alloca` structs (`(root, field_path) -> loans`),
    /// so overwriting one field (`w.s = v2.asSlice()`) clears only that field's old loans.
    pub(super) field_holding: AHashMap<(ValueId, String), Vec<Loan>>,
    /// Memory whose slots are not followed any more: it was given away, or lent to be changed.
    pub(super) opaque: AHashSet<ValueId>,
}

impl State {
    pub(super) fn join(&mut self, other: &State) {
        for (v, m) in &other.moved {
            // the first path that moved it names the move
            self.moved.entry(*v).or_insert_with(|| m.clone());
        }
        for (k, m) in &other.taken {
            self.taken.entry(k.clone()).or_insert_with(|| m.clone());
        }
        for (k, m) in &other.slots {
            self.slots.entry(k.clone()).or_insert_with(|| m.clone());
        }
        self.maybe_empty.extend(other.maybe_empty.iter().cloned());
        self.viewed.extend(other.viewed.iter().cloned());
        if !other.holding.is_empty() && !std::rc::Rc::ptr_eq(&self.holding, &other.holding) {
            let mine_map = std::rc::Rc::make_mut(&mut self.holding);
            for (memory, loans) in &*other.holding {
                let mine = mine_map.entry(*memory).or_default();
                for l in loans {
                    if !mine.contains(l) {
                        mine.push(l.clone());
                    }
                }
            }
        }
        for (k, loans) in &other.field_holding {
            let mine = self.field_holding.entry(k.clone()).or_default();
            for l in loans {
                if !mine.contains(l) {
                    mine.push(l.clone());
                }
            }
        }
        self.opaque.extend(other.opaque.iter().copied());
        self.live.extend(other.live.iter().copied());
        self.uninit.extend(other.uninit.iter().copied());
    }
}

/// A report with no places yet.
pub(in crate::parser::passes) fn report(kind: rep::Kind, primary: PassLoc) -> rep::Report {
    rep::Report {
        kind,
        primary,
        labels: Vec::new(),
    }
}

/// What the first pass over a function finds: the kind of each value and, for the structs
/// that hold buffers, the kind of each buffer in them.
pub(super) struct Flow {
    pub(super) kinds: AHashMap<ValueId, Kind>,
    pub(super) leaves: AHashMap<ValueId, Leaves>,
    pub(super) origin: AHashMap<ValueId, (PassLoc, rep::Origin)>,
    /// The loans a view or a struct holds.
    pub(super) loans: AHashMap<ValueId, Loans>,
    /// The value a view or a field was taken from.
    pub(super) parent: AHashMap<ValueId, ValueId>,
    pub(super) changed: bool,
}

impl Default for Flow {
    fn default() -> Self {
        Flow {
            kinds: AHashMap::new(),
            leaves: AHashMap::new(),
            origin: AHashMap::new(),
            loans: AHashMap::new(),
            parent: AHashMap::new(),
            changed: true,
        }
    }
}

impl Flow {
    /// `v` is `k` from `at`; the first thing found stays.
    pub(super) fn kind(&mut self, v: ValueId, k: Kind, at: PassLoc, why: rep::Origin) {
        if let std::collections::hash_map::Entry::Vacant(e) = self.kinds.entry(v) {
            e.insert(k);
            self.origin.insert(v, (at, why));
            self.changed = true;
        }
    }

    /// The loans `v` holds; like the leaves they only grow.
    pub(super) fn set_loans(&mut self, v: ValueId, from: Option<ValueId>, loans: Loans) {
        if let Some(from) = from {
            self.parent.entry(v).or_insert(from);
        }
        if loans.is_empty() {
            return;
        }
        let entry = self.loans.entry(v).or_default();
        for item in loans {
            if !entry.contains(&item) {
                entry.push(item);
                self.changed = true;
            }
        }
    }

    /// The part of the memory `v` is: the root it was taken from and the fields to it, through the
    /// loan it holds when it is a view of a struct's field.
    pub(super) fn place(&self, module: &Module, ctx: &Context, v: ValueId) -> (ValueId, Path) {
        place_with(&self.loans, module, ctx, v)
    }

    /// The leaves of `v`: they only grow as more of the function is seen, so a change is progress.
    pub(super) fn set_leaves(&mut self, v: ValueId, leaves: Leaves) {
        if leaves.is_empty() {
            return;
        }
        let entry = self.leaves.entry(v).or_default();
        for (path, kind) in leaves {
            if !entry.iter().any(|(p, _)| *p == path) {
                entry.push((path, kind));
                self.changed = true;
            }
        }
    }
}
