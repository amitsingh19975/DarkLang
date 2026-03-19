use ahash::AHashMap;
use dark_lang_adt::dom_tree::NodeIndex;
use smallvec::SmallVec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AliasResult {
    NoAlias,
    MayAlias,
    MustAlias,
}

impl AliasResult {
    pub fn is_no_alias(self) -> bool {
        self == Self::NoAlias
    }
    pub fn is_may_alias(self) -> bool {
        self == Self::MayAlias
    }
    pub fn is_must_alias(self) -> bool {
        self == Self::MustAlias
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Origin<K: Clone + Eq + std::hash::Hash> {
    /// Fresh stack allocation — unique per node.
    AllocStack(/* alloc node */ u32),
    /// Fresh heap allocation — unique per node.
    AllocHeap(/* alloc node */ u32),
    /// Named static variable — fixed address.
    Static(K),
    /// Read-only data segment.
    Data(K),
    /// Incoming pointer parameter — may alias anything.
    Param(u32),
    /// Param with NO_ALIAS attr — distinct indices proven non-aliasing
    NoAliasParam(u32),
    /// Function / extern address — not writable.
    FuncAddr,
    /// Came from a Load, call return, or anything we can't track.
    Unknown,
}

impl<K: Clone + Eq + std::hash::Hash> Origin<K> {
    fn is_local(&self) -> bool {
        matches!(self, Self::AllocStack(_) | Self::AllocHeap(_))
    }

    fn is_readonly(&self) -> bool {
        matches!(self, Self::Data(_) | Self::FuncAddr)
    }
}

#[derive(Debug, Clone, Default)]
pub struct OriginSet<K: Clone + Eq + std::hash::Hash>(SmallVec<[Origin<K>; 2]>);

impl<K: Clone + Eq + std::hash::Hash> OriginSet<K> {
    pub fn single(o: Origin<K>) -> Self {
        let mut s = SmallVec::new();
        s.push(o);
        Self(s)
    }

    pub fn unknown() -> Self {
        Self::single(Origin::Unknown)
    }

    pub fn insert(&mut self, o: Origin<K>) {
        if !self.0.contains(&o) {
            self.0.push(o);
        }
    }

    pub fn merge(&mut self, other: &OriginSet<K>) {
        for o in &other.0 {
            self.insert(o.clone());
        }
    }

    pub fn contains_unknown(&self) -> bool {
        self.0.contains(&Origin::Unknown)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Origin<K>> {
        self.0.iter()
    }

    pub fn all_readonly(&self) -> bool {
        !self.0.is_empty() && self.0.iter().all(|o| o.is_readonly())
    }

    pub fn is_single_local(&self) -> bool {
        self.0.len() == 1 && self.0[0].is_local()
    }
}

/// The alias algorithm needs to know, for each value-producing node:
///   1. Whether it is pointer-typed (skip non-pointers).
///   2. What its *direct* origin is, before propagating through inputs.
///   3. Which input nodes it derives its pointer from (for GEP, cast, select, φ).
pub enum NodeOrigin<V: NodeIndex, K: Clone + Eq + std::hash::Hash> {
    /// This node is not pointer-typed; skip it.
    NotPtr,

    /// The node has a known fixed origin (Alloc, StaticAddr, Param, …).
    Fixed(Origin<K>),

    /// The origin is inherited from one or more input nodes (GEP, cast, select).
    /// The alias engine looks up each input's origin set and merges them.
    Derived(SmallVec<[V; 2]>),

    /// φ-node: same as Derived but handled in the fixpoint pass.
    Phi(SmallVec<[V; 4]>),

    /// We can't determine origin (Load result, FFI call return).
    Unknown,
}

/// Implemented by any IR that can supply per-node origin info.
pub trait AliasNodes {
    type Node: NodeIndex;
    /// Key type used to distinguish named statics/data.
    type Key: Clone + Eq + std::hash::Hash + std::fmt::Debug;

    /// Total number of nodes (for Vec sizing).
    fn node_count(&self) -> usize;

    /// Iterator over (node_id, inputs) in the order the IR stores them.
    /// The alias engine calls this to walk nodes in RPO block order.
    fn node_origin(&self, node: Self::Node) -> NodeOrigin<Self::Node, Self::Key>;

    /// All nodes in RPO order (block by block, inst by inst).
    /// Returns (node_id) for each instruction.
    fn nodes_in_rpo(&self) -> Vec<Self::Node>;
}

#[derive(Debug, Clone)]
pub struct AliasInfo<V: NodeIndex, K: Clone + Eq + std::hash::Hash + std::fmt::Debug> {
    origins: AHashMap<V, OriginSet<K>>,
}

impl<V, K> AliasInfo<V, K>
where
    V: NodeIndex,
    K: Clone + Eq + std::hash::Hash + std::fmt::Debug + Default,
{
    // ── Construction ──────────────────────────────────────────────────────────

    pub fn compute<G>(graph: &G) -> Self
    where
        G: AliasNodes<Node = V, Key = K>,
    {
        let mut origins: AHashMap<V, OriginSet<K>> = AHashMap::new();
        let rpo = graph.nodes_in_rpo();

        // Pass 1: non-phi nodes in RPO order.
        for &nid in &rpo {
            match graph.node_origin(nid) {
                NodeOrigin::NotPtr => {}
                NodeOrigin::Fixed(o) => {
                    origins.insert(nid, OriginSet::single(o));
                }
                NodeOrigin::Derived(inputs) => {
                    let mut set = OriginSet::default();

                    for inp in inputs {
                        if let Some(o) = origins.get(&inp) {
                            set.merge(o);
                        } else {
                            set.insert(Origin::Unknown);
                        }
                    }

                    origins.insert(nid, set);
                }
                NodeOrigin::Phi(_) => {
                    origins.entry(nid).or_default();
                }
                NodeOrigin::Unknown => {
                    origins.insert(nid, OriginSet::unknown());
                }
            }
        }

        // Pass 2: fixpoint for φ-nodes.
        let mut changed = true;
        while changed {
            changed = false;

            for &nid in &rpo {
                let inputs = if let NodeOrigin::Phi(inputs) = graph.node_origin(nid) {
                    inputs
                } else {
                    continue;
                };

                let mut merged = OriginSet::default();

                for inp in &inputs {
                    if let Some(o) = origins.get(inp) {
                        merged.merge(o);
                    } else {
                        merged.insert(Origin::Unknown);
                    }
                }

                let cur = origins.entry(nid).or_default();
                let before = cur.0.len();

                cur.merge(&merged);
                if cur.0.len() != before {
                    changed = true;
                }
            }
        }

        Self { origins }
    }

    pub fn alias(&self, p: V, q: V) -> AliasResult {
        match (self.origins.get(&p), self.origins.get(&q)) {
            (None, _) | (_, None) => AliasResult::MayAlias,
            (Some(op), Some(oq)) => {
                // MustAlias: singleton sets with the same named location.
                if op.0.len() == 1 && oq.0.len() == 1 {
                    match (&op.0[0], &oq.0[0]) {
                        (Origin::Static(a), Origin::Static(b)) if a == b => {
                            return AliasResult::MustAlias;
                        }
                        (Origin::Data(a), Origin::Data(b)) if a == b => {
                            return AliasResult::MustAlias;
                        }
                        _ => {}
                    }
                }
                if Self::origins_no_alias(op, oq) {
                    AliasResult::NoAlias
                } else {
                    AliasResult::MayAlias
                }
            }
        }
    }

    pub fn store_does_not_affect_load(&self, store_ptr: V, load_ptr: V) -> bool {
        self.alias(store_ptr, load_ptr).is_no_alias()
    }

    /// True if `ptr` is a fresh local allocation that cannot escape.
    pub fn is_local_noalias(&self, ptr: V) -> bool {
        self.origins
            .get(&ptr)
            .map_or(false, |s| s.is_single_local())
    }

    /// True if `ptr` points only into read-only memory.
    pub fn is_readonly(&self, ptr: V) -> bool {
        self.origins.get(&ptr).map_or(false, |s| s.all_readonly())
    }

    pub fn origins_of(&self, ptr: V) -> Option<&OriginSet<K>> {
        self.origins.get(&ptr)
    }

    fn origins_no_alias(a: &OriginSet<K>, b: &OriginSet<K>) -> bool {
        if a.contains_unknown() || b.contains_unknown() {
            return false;
        }
        for oa in a.iter() {
            for ob in b.iter() {
                if !Self::pair_no_alias(oa, ob) {
                    return false;
                }
            }
        }
        true
    }

    fn pair_no_alias(a: &Origin<K>, b: &Origin<K>) -> bool {
        use Origin::*;
        match (a, b) {
            (NoAliasParam(_), Param(_)) | (Param(_), NoAliasParam(_)) => false,
            (Static(_) | Data(_) | AllocStack(_) | AllocHeap(_), FuncAddr)
            | (Static(_) | Data(_) | FuncAddr, AllocStack(_) | AllocHeap(_)) => true,
            (AllocStack(x), AllocStack(y)) => x != y,
            (AllocHeap(x), AllocHeap(y)) => x != y,
            (AllocStack(_), AllocHeap(_)) | (AllocHeap(_), AllocStack(_)) => true,
            (Static(x), Static(y)) => x != y,
            (Data(x), Data(y)) => x != y,
            (Static(_), Data(_)) | (Data(_), Static(_)) => true,
            (Param(_), _) | (_, Param(_)) => false,
            (NoAliasParam(x), NoAliasParam(y)) => x != y,
            // NoAliasParam vs allocations: never aliases a fresh local alloc.
            (NoAliasParam(_), AllocStack(_) | AllocHeap(_))
            | (AllocStack(_) | AllocHeap(_), NoAliasParam(_)) => true,
            // NoAliasParam vs static/data/func: may alias (could be a pointer to a global).
            (NoAliasParam(_), _) | (_, NoAliasParam(_)) => false,
            (Unknown, _) | (_, Unknown) => false,
            _ => false,
        }
    }
}
