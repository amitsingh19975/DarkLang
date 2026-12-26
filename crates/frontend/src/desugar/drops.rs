//! Single-place last-use `@drop` insertion pass over desugared [`Body`] IR.
//!
//! All automatic `@drop` (`Kind::Drop`) placement for Dark values happens here (once per function
//! and closure body, after `defer` expansion and `Kind::MarkMoved` emission):
//!
//! - **Last-use destruction**: every owned local and `move` parameter is dropped immediately after
//!   its last use (and the last use of any borrow/view/pointer/closure derived from it), rather than
//!   waiting until lexical scope exit.
//! - **Seamless `defer` interleaving**: because `defer` statements are expanded at every scope exit
//!   before this pass runs, any variable referenced by a `defer` stays live until that `defer` runs
//!   and is dropped immediately after it (interleaving `defer` and `@drop` in strict LIFO order
//!   across nested scopes and early exits), while variables *not* referenced by any `defer` drop
//!   eagerly at their last use before `defer` runs.
//! - **Branch-precise drops**: on `Kind::If`, if a value is live on one arm and not the other, it is
//!   dropped at the entry of the arm that does not use it (synthesizing an `else` block when needed).
//! - **Loop safety**: outer values used inside a loop stay live across every iteration and drop right
//!   after the loop finishes; values declared inside a loop body, at any depth (a `match`'s subject, an
//!   arm's binding), drop at their last use per iteration (and before `break`/`continue` when still live).
//! - **Moves are not borrows**: a local that took a target's value does not keep that target live.
//! - **Tie-breaking**: multiple values dying at the same point drop in reverse creation order (LIFO).

use dark_lang_adt::map::FastMap;
use smallvec::SmallVec;

use super::core::{Arg, AssertLabel, Body, CoreId, CoreRange, DropTarget, DynSource, Kind, LocalId, LoopId, Node, OutlinedCol, OutlinedRoot, Place, Root, ClosureBody};
use crate::ids::TypeId;
use crate::session::Session;
use crate::syntax::NodeId;
use crate::types::ty::Type;

/// Compact bitset over a function's owned droppable targets (inline `u64` for `<= 64` targets).
#[derive(Clone, PartialEq, Eq, Debug)]
struct TargetSet {
    words: SmallVec<[u64; 1]>,
}

impl TargetSet {
    #[inline]
    fn empty(count: usize) -> Self {
        let nwords = count.div_ceil(64).max(1);
        let mut words = SmallVec::with_capacity(nwords);
        words.resize(nwords, 0);
        Self { words }
    }

    #[inline]
    fn insert(&mut self, idx: usize) -> bool {
        let w = idx / 64;
        let bit = 1u64 << (idx % 64);
        let prev = self.words[w];
        self.words[w] = prev | bit;
        (prev & bit) == 0
    }

    #[inline]
    fn remove(&mut self, idx: usize) {
        let w = idx / 64;
        let bit = 1u64 << (idx % 64);
        self.words[w] &= !bit;
    }

    #[inline]
    fn contains(&self, idx: usize) -> bool {
        let w = idx / 64;
        (self.words[w] & (1u64 << (idx % 64))) != 0
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    #[inline]
    fn union_with(&mut self, other: &TargetSet) -> bool {
        let mut changed = false;
        for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
            let next = *a | b;
            if next != *a {
                *a = next;
                changed = true;
            }
        }
        changed
    }

    #[inline]
    fn diff_with(&mut self, other: &TargetSet) {
        for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
            *a &= !b;
        }
    }

    #[inline]
    fn intersect_with(&mut self, other: &TargetSet) {
        for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
            *a &= b;
        }
    }

    #[inline]
    fn diff(&self, other: &TargetSet) -> TargetSet {
        let mut out = self.clone();
        out.diff_with(other);
        out
    }

    #[inline]
    fn union(&self, other: &TargetSet) -> TargetSet {
        let mut out = self.clone();
        out.union_with(other);
        out
    }

    /// Iterates set target indices in descending (LIFO / reverse-creation) order.
    fn iter_rev(&self) -> SmallVec<[usize; 4]> {
        let mut out = SmallVec::new();
        for (wi, &word) in self.words.iter().enumerate().rev() {
            let mut w = word;
            while w != 0 {
                let bit = 63 - w.leading_zeros() as usize;
                out.push(wi * 64 + bit);
                w &= !(1u64 << bit);
            }
        }
        out
    }
}

/// What desugaring knows about ownership that the IR does not say.
#[derive(Default, Clone)]
pub(crate) struct DropFacts {
    /// `(local, from)`: `local` took the value of `from` (or a part of it), which is marked moved with it.
    pub(crate) moved: SmallVec<[(LocalId, DropTarget); 4]>,
    /// Per loop, the range of the owned targets declared inside it.
    pub(crate) in_loop: SmallVec<[(LoopId, u32, u32); 4]>,
}

/// Whether `value` is a closure literal whose value never has anything to drop: not on the heap, and holding nothing but
/// borrows and copies.
pub(super) fn owns_nothing(s: &Session, nodes: &[Node], closures: &[ClosureBody], value: CoreId) -> bool {
    let mut value = value;
    while let Kind::Block { value: Some(last), .. } = nodes[value.0 as usize].kind {
        value = last;
    }
    let Kind::MakeClosure { closure, .. } = nodes[value.0 as usize].kind else { return false };
    let closure = &closures[closure as usize];
    if closure.called_once {
        return true;
    }
    // Single <= 32-bit scalar capture is packed inline into the tagged env word (no heap allocation).
    if closure.captures.len() == 1
        && !closure.captures[0].by_ref
        && !closure.body.locals[closure.captures[0].local.0 as usize].assigned
        && matches!(
            s.types.get(closure.captures[0].ty),
            crate::types::ty::Type::Mask { lanes: 1, scalable: false }
                | crate::types::ty::Type::Int { bits: 8 | 16 | 32, lanes: 1, scalable: false, .. }
                | crate::types::ty::Type::Float {
                    format: crate::types::ty::FloatFormat::F32,
                    lanes: 1,
                    scalable: false,
                }
        )
    {
        return true;
    }
    let on_heap = closure.owned
        && closure.escapes
        && !closure.captures.is_empty()
        && closure.captures.iter().all(|c| !c.by_ref);
    !on_heap && closure.captures.iter().all(|c| c.by_ref || crate::types::header::is_copy(s, c.ty))
}

/// Inserts all `Kind::Drop` nodes into `body` in one unified last-use pass.
pub(super) fn insert_last_use_drops(
    s: &Session,
    body: &mut Body,
    owned_targets: &[(DropTarget, TypeId)],
    facts: &DropFacts,
) {
    // a local made from a closure that owns nothing, and never given another value, has nothing to drop: it needs no call,
    // and nothing keeps the closure's address for one (a `gpu.launch` body is only found while it is passed as it is)
    let idle: dark_lang_adt::map::FastSet<LocalId> = body
        .nodes
        .iter()
        .filter_map(|node| match node.kind {
            Kind::Let { local, value } if !body.locals[local.0 as usize].assigned && owns_nothing(s, &body.nodes, &body.closures, value) => Some(local),
            _ => None,
        })
        .collect();
    let owned_targets: Vec<(DropTarget, TypeId)> = owned_targets
        .iter()
        .copied()
        .filter(|&(target, _)| !matches!(target, DropTarget::Local(l) if idle.contains(&l)))
        .collect();
    let owned_targets = owned_targets.as_slice();
    if owned_targets.is_empty() {
        return;
    }

    let n = owned_targets.len();
    let num_locals = body.locals.len();
    let mut local_to_idx: Vec<u32> = vec![u32::MAX; num_locals];
    let mut max_param: usize = 0;
    for &(target, _) in owned_targets {
        if let DropTarget::Param(p) = target {
            max_param = max_param.max(p as usize + 1);
        }
    }
    let mut param_to_idx: Vec<u32> = vec![u32::MAX; max_param];
    for (idx, &(target, _)) in owned_targets.iter().enumerate() {
        match target {
            DropTarget::Local(l) => {
                let slot = l.0 as usize;
                if slot < local_to_idx.len() && local_to_idx[slot] == u32::MAX {
                    local_to_idx[slot] = idx as u32;
                }
            }
            DropTarget::Param(p) => {
                let slot = p as usize;
                if slot < param_to_idx.len() && param_to_idx[slot] == u32::MAX {
                    param_to_idx[slot] = idx as u32;
                }
            }
        }
    }

    let bool_ty = s.well_known.default_bool.and_then(|e| match s.entities.header(e) {
        Some(crate::types::header::Header::Constant(crate::comptime::value::CtValue::Type(t))) => Some(*t),
        _ => None,
    });

    let breaks = body
        .nodes
        .iter()
        .filter_map(|node| match node.kind {
            Kind::Break { to, value: Some(v) } => Some((to, v)),
            _ => None,
        })
        .collect();

    let mut pass = DropPass {
        s,
        facts,
        breaks,
        body,
        targets: owned_targets,
        n,
        bool_ty,
        local_to_idx,
        param_to_idx,
        local_deps: vec![TargetSet::empty(n); num_locals],
        pinned: TargetSet::empty(n),
        pinned_open: TargetSet::empty(n),
        exits: FastMap::default(),
    };

    pass.build_deps();

    let root = pass.body.root;
    let empty = TargetSet::empty(n);
    let (mut new_root, live_entry, unreach) = pass.process_node(root, &empty, false);

    // Any owned `move` parameter never used anywhere in the body drops immediately at function entry
    // in reverse parameter order (LIFO).
    if !unreach {
        let mut unused_params = TargetSet::empty(n);
        for (idx, &(target, _)) in owned_targets.iter().enumerate() {
            if matches!(target, DropTarget::Param(_)) && !live_entry.contains(idx) {
                unused_params.insert(idx);
            }
        }
        if !unused_params.is_empty() {
            let at = pass.body.node(new_root).at;
            new_root = pass.prepend_drops(new_root, &unused_params, at);
        }
    }

    pass.body.root = new_root;
}

struct DropPass<'a> {
    s: &'a Session,
    facts: &'a DropFacts,
    /// Every `break` with a value: what flows out of the scope it leaves.
    breaks: SmallVec<[(LoopId, CoreId); 8]>,
    body: &'a mut Body,
    targets: &'a [(DropTarget, TypeId)],
    n: usize,
    bool_ty: Option<TypeId>,
    local_to_idx: Vec<u32>,
    param_to_idx: Vec<u32>,
    /// For each `LocalId`, the set of owned targets it may hold a borrow/view/pointer/closure to.
    local_deps: Vec<TargetSet>,
    /// Owned targets whose raw address/derived pointer escapes into opaque memory (`#ir`, deref store,
    /// `KeyPathSet`, or outer param): kept live until the end of their declaring block.
    pinned: TargetSet,
    /// The pinned targets of the blocks being walked: a `return` inside them keeps them alive, and drops them as it leaves.
    pinned_open: TargetSet,
    /// Active `LoopId` -> `(break_live_after, continue_live_after)`.
    exits: FastMap<LoopId, (TargetSet, TargetSet)>,
}

impl<'a> DropPass<'a> {
    #[inline]
    fn unit(&self) -> TypeId {
        self.s.types.unit()
    }

    #[inline]
    fn push_node(&mut self, kind: Kind, ty: TypeId, at: NodeId) -> CoreId {
        self.body.nodes.push(Node { kind, ty, at });
        CoreId(self.body.nodes.len() as u32 - 1)
    }

    #[inline]
    fn push_items(&mut self, slice: &[CoreId]) -> CoreRange {
        if slice.is_empty() {
            return CoreRange::EMPTY;
        }
        let start = self.body.items.len() as u32;
        self.body.items.extend_from_slice(slice);
        CoreRange { start, len: slice.len() as u32 }
    }

    #[inline]
    fn hidden_temp(&mut self, at: NodeId, ty: TypeId) -> LocalId {
        let id = LocalId(self.body.locals.len() as u32);
        self.body.locals.push(super::core::Local { ty, assigned: false, at, name: None });
        self.local_to_idx.push(u32::MAX);
        self.local_deps.push(TargetSet::empty(self.n));
        id
    }

    #[inline(always)]
    fn local_idx(&self, l: LocalId) -> Option<usize> {
        let v = *self.local_to_idx.get(l.0 as usize)?;
        (v != u32::MAX).then_some(v as usize)
    }

    #[inline(always)]
    fn param_idx(&self, p: u16) -> Option<usize> {
        let v = *self.param_to_idx.get(p as usize)?;
        (v != u32::MAX).then_some(v as usize)
    }

    #[inline(always)]
    fn target_idx(&self, t: DropTarget) -> Option<usize> {
        match t {
            DropTarget::Local(l) => self.local_idx(l),
            DropTarget::Param(p) => self.param_idx(p),
        }
    }

    /// True if a value of type `ty` could possibly carry a pointer, slice, view, closure, or
    /// borrow (directly or inside a struct/tuple/array/enum). Plain copy scalars return `false`.
    #[inline]
    fn is_borrow_carrying_ty(&self, ty: TypeId) -> bool {
        if Some(ty) == self.bool_ty {
            return false;
        }
        !matches!(
            self.s.types.get(ty),
            Type::Int { .. }
                | Type::Index { .. }
                | Type::Float { .. }
                | Type::Within { .. }
                | Type::Mask { .. }
                | Type::Unit
                | Type::Never
                | Type::Error
                | Type::Type
                | Type::Deferred
        )
    }

    /// Adds direct target + transitive dependency bits for `local` into `out`.
    #[inline]
    fn add_local_uses(&self, l: LocalId, out: &mut TargetSet) {
        if let Some(idx) = self.local_idx(l) {
            out.insert(idx);
        }
        if let Some(deps) = self.local_deps.get(l.0 as usize) {
            out.union_with(deps);
        }
    }

    #[inline]
    fn add_param_uses(&self, p: u16, out: &mut TargetSet) {
        if let Some(idx) = self.param_idx(p) {
            out.insert(idx);
        }
    }

    #[inline]
    fn add_target_uses(&self, t: DropTarget, out: &mut TargetSet) {
        match t {
            DropTarget::Local(l) => self.add_local_uses(l, out),
            DropTarget::Param(p) => self.add_param_uses(p, out),
        }
    }

    /// Collects owned targets whose borrow/pointer/view/closure can flow out of expression `id`.
    fn expr_borrow_sources(&self, id: CoreId, out: &mut TargetSet) {
        let node = self.body.node(id);
        let ty = node.ty;
        match &node.kind {
            Kind::Local(l) => {
                if self.is_borrow_carrying_ty(ty) {
                    self.add_local_uses(*l, out);
                }
            }
            Kind::Param(p) => {
                if self.is_borrow_carrying_ty(ty) {
                    self.add_param_uses(*p, out);
                }
            }
            Kind::Global(_) => {}
            Kind::AddrOf(inner) => {
                self.collect_any_target_refs(*inner, out);
            }
            Kind::SliceFromArray { array: Some(a), .. } => {
                self.collect_any_target_refs(*a, out);
            }
            Kind::VariadicSliceConcat { parts, .. } => {
                let items: SmallVec<[CoreId; 8]> = self.body.items(*parts).iter().copied().collect();
                for p in items {
                    self.collect_any_target_refs(p, out);
                }
            }
            Kind::MakeClosure { captures, .. } | Kind::CallClosure { args: captures, .. } => {
                for a in self.body.args(*captures) {
                    match a {
                        Arg::Value(v) => self.collect_any_target_refs(*v, out),
                        Arg::Place(p) => self.place_target_refs(*p, out),
                        _ => {}
                    }
                }
            }
            Kind::OutlinedLoop(ol) => {
                for col in &ol.cols {
                    match col {
                        OutlinedCol::Invariant(Arg::Value(v)) => self.collect_any_target_refs(*v, out),
                        OutlinedCol::Invariant(Arg::Place(p)) => self.place_target_refs(*p, out),
                        OutlinedCol::FieldOffset { root: OutlinedRoot::Local(l), .. } => {
                            if let Some(ti) = self.target_idx(DropTarget::Local(*l)) {
                                out.insert(ti);
                            }
                        }
                        OutlinedCol::FieldOffset { root: OutlinedRoot::Param(p), .. } => {
                            if let Some(ti) = self.target_idx(DropTarget::Param(*p)) {
                                out.insert(ti);
                            }
                        }
                        _ => {}
                    }
                }
            }
            Kind::MakeDyn { source, owned: false, .. } => match source {
                DynSource::Place(p) => self.place_target_refs(*p, out),
                DynSource::Value(v) => self.collect_any_target_refs(*v, out),
            },
            Kind::MakeDyn { source, owned: true, .. } => match source {
                DynSource::Place(p) => self.place_target_refs(*p, out),
                DynSource::Value(v) => self.expr_borrow_sources(*v, out),
            },
            Kind::Call { args, .. } | Kind::IndirectCall { args, .. } => {
                if self.is_borrow_carrying_ty(ty) {
                    for a in self.body.args(*args) {
                        match a {
                            Arg::Place(p) => self.place_target_refs(*p, out),
                            Arg::Value(v) => {
                                if self.is_borrow_carrying_ty(self.body.node(*v).ty) {
                                    self.expr_borrow_sources(*v, out);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            Kind::DynCall { receiver, args, .. } => {
                if self.is_borrow_carrying_ty(ty) {
                    self.expr_borrow_sources(*receiver, out);
                    for a in self.body.args(*args) {
                        match a {
                            Arg::Place(p) => self.place_target_refs(*p, out),
                            Arg::Value(v) => {
                                if self.is_borrow_carrying_ty(self.body.node(*v).ty) {
                                    self.expr_borrow_sources(*v, out);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            Kind::Struct(items)
            | Kind::Tuple(items)
            | Kind::Array(items)
            | Kind::Variant { payload: items, .. } => {
                for &it in self.body.items(*items) {
                    self.expr_borrow_sources(it, out);
                }
            }
            Kind::Union { value, .. }
            | Kind::Field { base: value, .. }
            | Kind::Element { base: value, .. }
            | Kind::ArrayElem { base: value, .. }
            | Kind::Payload { value, .. }
            | Kind::Deref(value)
            | Kind::DynField { receiver: value, .. } => {
                if self.is_borrow_carrying_ty(ty) {
                    self.expr_borrow_sources(*value, out);
                }
            }
            Kind::ArrayIndex { base, .. } | Kind::KeyPathGet { base, .. } => {
                if self.is_borrow_carrying_ty(ty) {
                    self.expr_borrow_sources(*base, out);
                }
            }
            Kind::Block { value: Some(v), .. } => self.expr_borrow_sources(*v, out),
            Kind::If { then, otherwise, .. } => {
                if self.is_borrow_carrying_ty(ty) {
                    self.expr_borrow_sources(*then, out);
                    if let Some(els) = otherwise {
                        self.expr_borrow_sources(*els, out);
                    }
                }
            }
            Kind::Scope { id, body } => {
                if self.is_borrow_carrying_ty(ty) {
                    self.expr_borrow_sources(*body, out);
                    for &(_, v) in self.breaks.iter().filter(|(to, _)| to == id) {
                        self.expr_borrow_sources(v, out);
                    }
                }
            }
            Kind::Unit
            | Kind::Int(_)
            | Kind::BigInt(_)
            | Kind::Real(_)
            | Kind::Bool(_)
            | Kind::Const(_)
            | Kind::Fold { .. }
            | Kind::TraitHolds { .. }
            | Kind::TypeCmp { .. }
            | Kind::CtBuiltin { .. }
            | Kind::CtQuote(_)
            | Kind::CtTokens(_)
            | Kind::CtInterp(_)
            | Kind::Bytes(_)
            | Kind::SliceFromArray { array: None, .. }
            | Kind::Is { .. }
            | Kind::Compare { .. }
            | Kind::GenOp { .. }
            | Kind::Not(_)
            | Kind::KeyPathOffset(_)
            | Kind::KeyPathInfo(_)
            | Kind::KeyPathSet { .. }
            | Kind::WitnessVTable { .. }
            | Kind::WitnessMethod { .. }
            | Kind::WitnessFieldOffset { .. }
            | Kind::WitnessLayout { .. }
            | Kind::VTableMeta { .. }
            | Kind::DynUpcast { .. }
            | Kind::MemberDropThunk { .. }
            | Kind::DropFn { .. }
            | Kind::Ir { .. }
            | Kind::Block { value: None, .. }
            | Kind::Let { .. }
            | Kind::Assign { .. }
            | Kind::While { .. }
            | Kind::Counted { .. }
            | Kind::Parallel(_)
            | Kind::Break { .. }
            | Kind::Continue(_)
            | Kind::Assert { .. }
            | Kind::Panic { .. }
            | Kind::Lifting { .. }
            | Kind::IntAssume(_)
            | Kind::IntBase(_)
            | Kind::IntHolds { .. }
            | Kind::TypeInfoField { .. }
            | Kind::TypeInfo { .. }
            | Kind::Drop { .. }
            | Kind::IfAlive { .. }
            | Kind::MarkMoved(_) | Kind::Undefined(_)
            | Kind::Return(_)
            | Kind::Yield(_)
            | Kind::Unreachable => {}
        }
    }

    fn place_target_refs(&self, p: Place, out: &mut TargetSet) {
        match p.root {
            Root::Local(l) => self.add_local_uses(l, out),
            Root::Param(idx) => self.add_param_uses(idx, out),
            Root::Global(_) => {}
            Root::Expr(e) => self.collect_any_target_refs(e, out),
        }
    }

    fn collect_any_target_refs(&self, id: CoreId, out: &mut TargetSet) {
        let mut dummy_moves = TargetSet::empty(self.n);
        let mut dummy_cf = false;
        self.collect_uses_and_moves(id, out, &mut dummy_moves, &mut dummy_cf);
    }

    /// Whether `local` is a `Context`: the one a block that assigns `context` has of its own.
    fn is_context_local(&self, local: LocalId) -> bool {
        self.s.context_types().is_some_and(|(context, _)| self.body.local(local).ty == context)
    }

    /// Fixed-point propagation of borrow/pointer/view/closure dependencies across locals.
    /// Pre-collects only dependency-bearing node indices once by reference (zero `Kind` cloning).
    fn build_deps(&mut self) {
        let mut dep_nodes: SmallVec<[u32; 16]> = SmallVec::new();
        for (i, node) in self.body.nodes.iter().enumerate() {
            let relevant = match &node.kind {
                Kind::Let { local, .. } => self.is_borrow_carrying_ty(self.body.local(*local).ty),
                Kind::Assign { .. } | Kind::KeyPathSet { .. } | Kind::Ir { .. } => true,
                Kind::Call { args, .. }
                | Kind::IndirectCall { args, .. }
                | Kind::DynCall { args, .. } => self
                    .body
                    .args(*args)
                    .iter()
                    .any(|a| matches!(a, Arg::Place(_))),
                _ => false,
            };
            if relevant {
                dep_nodes.push(i as u32);
            }
        }
        if dep_nodes.is_empty() {
            return;
        }

        for _ in 0..8 {
            let mut changed = false;
            for &idx_u32 in &dep_nodes {
                let i = idx_u32 as usize;
                match &self.body.nodes[i].kind {
                    Kind::Let { local, value } => {
                        let (local, value) = (*local, *value);
                        let mut srcs = TargetSet::empty(self.n);
                        self.expr_borrow_sources(value, &mut srcs);
                        if let Some(self_idx) = self.local_idx(local) {
                            srcs.remove(self_idx);
                        }
                        for &(_, from) in self.facts.moved.iter().filter(|(l, _)| *l == local) {
                            if let Some(from_idx) = self.target_idx(from) {
                                srcs.remove(from_idx);
                            }
                        }
                        if self.local_deps[local.0 as usize].union_with(&srcs) {
                            changed = true;
                        }
                        if self.is_context_local(local) && self.pinned.union_with(&srcs) {
                            changed = true;
                        }
                    }
                    Kind::Assign { place, value } => {
                        let (place, value) = (*place, *value);
                        let mut srcs = TargetSet::empty(self.n);
                        self.expr_borrow_sources(value, &mut srcs);
                        if !srcs.is_empty() {
                            match place.root {
                                Root::Local(l) => {
                                    // every call reads the context without naming it: what it is given lives as long as its block
                                    if self.is_context_local(l) && self.pinned.union_with(&srcs) {
                                        changed = true;
                                    }
                                    if self.is_borrow_carrying_ty(self.body.local(l).ty) {
                                        if let Some(self_idx) = self.local_idx(l) {
                                            srcs.remove(self_idx);
                                        }
                                        if self.local_deps[l.0 as usize].union_with(&srcs) {
                                            changed = true;
                                        }
                                    }
                                }
                                Root::Param(_) | Root::Global(_) | Root::Expr(_) => {
                                    if self.pinned.union_with(&srcs) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    Kind::KeyPathSet { value, .. } => {
                        let value = *value;
                        let mut srcs = TargetSet::empty(self.n);
                        self.expr_borrow_sources(value, &mut srcs);
                        if self.pinned.union_with(&srcs) {
                            changed = true;
                        }
                    }
                    Kind::Ir { .. } => {
                        let mut srcs = TargetSet::empty(self.n);
                        if let Kind::Ir { values, .. } = &self.body.nodes[i].kind {
                            for (_, v) in values.iter() {
                                self.expr_borrow_sources(*v, &mut srcs);
                            }
                        }
                        if self.pinned.union_with(&srcs) {
                            changed = true;
                        }
                    }
                    Kind::Call { args, .. }
                    | Kind::IndirectCall { args, .. }
                    | Kind::DynCall { args, .. } => {
                        let args_range = *args;
                        let dyn_recv = match self.body.nodes[i].kind {
                            Kind::DynCall { receiver, .. } => Some(receiver),
                            _ => None,
                        };
                        let mut all_srcs = TargetSet::empty(self.n);
                        if let Some(recv) = dyn_recv {
                            self.expr_borrow_sources(recv, &mut all_srcs);
                        }
                        for a in self.body.args(args_range) {
                            match *a {
                                Arg::Place(p) => self.place_target_refs(p, &mut all_srcs),
                                Arg::Value(v) => {
                                    if self.is_borrow_carrying_ty(self.body.node(v).ty) {
                                        self.expr_borrow_sources(v, &mut all_srcs);
                                    }
                                }
                                _ => {}
                            }
                        }
                        if !all_srcs.is_empty() {
                            let start = args_range.start as usize;
                            let end = start + args_range.len as usize;
                            for a_idx in start..end {
                                if let Arg::Place(p) = self.body.args[a_idx] {
                                    match p.root {
                                        Root::Local(l) => {
                                            if self.is_borrow_carrying_ty(self.body.local(l).ty) {
                                                let mut filtered = all_srcs.clone();
                                                if let Some(self_idx) = self.local_idx(l) {
                                                    filtered.remove(self_idx);
                                                }
                                                if self.local_deps[l.0 as usize].union_with(&filtered) {
                                                    changed = true;
                                                }
                                            }
                                        }
                                        Root::Param(_) | Root::Global(_) | Root::Expr(_) => {
                                            // what is written into is not what is stored there: `g.*.q.push(v)` keeps `v`, not `g`
                                            let mut own = TargetSet::empty(self.n);
                                            self.place_target_refs(p, &mut own);
                                            let mut filtered = all_srcs.diff(&own);
                                            if let Root::Param(pi) = p.root
                                                && let Some(self_idx) = self.param_idx(pi)
                                            {
                                                filtered.remove(self_idx);
                                            }
                                            if self.pinned.union_with(&filtered) {
                                                changed = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Collects all owned target uses and unconditional `MarkMoved` transfers inside subtree `id`.
    /// Sets `has_cf = true` if any nested control-flow node is encountered, allowing callers to skip
    /// `process_nested_in_flat` entirely for flat expressions.
    fn collect_uses_and_moves(&self, id: CoreId, uses: &mut TargetSet, moves: &mut TargetSet, has_cf: &mut bool) {
        match &self.body.node(id).kind {
            Kind::Local(l) => self.add_local_uses(*l, uses),
            Kind::Param(p) => self.add_param_uses(*p, uses),
            Kind::Global(_) | Kind::Undefined(_) => {}
            Kind::MarkMoved(t) => {
                self.add_target_uses(*t, uses);
                if let Some(idx) = self.target_idx(*t) {
                    moves.insert(idx);
                }
            }
            Kind::Drop { target, .. } => {
                self.add_target_uses(*target, uses);
            }
            Kind::IfAlive { target, body } => {
                *has_cf = true;
                self.add_target_uses(*target, uses);
                let mut bm = TargetSet::empty(self.n);
                self.collect_uses_and_moves(*body, uses, &mut bm, has_cf);
            }
            Kind::Let { local, value } => {
                let mut inner_uses = TargetSet::empty(self.n);
                self.collect_uses_and_moves(*value, &mut inner_uses, moves, has_cf);
                if let Some(idx) = self.local_idx(*local) {
                    inner_uses.remove(idx);
                    moves.remove(idx);
                }
                uses.union_with(&inner_uses);
            }
            Kind::Assign { place, value } => {
                self.collect_uses_and_moves(*value, uses, moves, has_cf);
                self.place_uses(*place, uses, moves, has_cf);
                if place.fields.is_empty() {
                    let t = match place.root {
                        Root::Local(l) => Some(DropTarget::Local(l)),
                        Root::Param(p) => Some(DropTarget::Param(p)),
                        Root::Global(_) | Root::Expr(_) => None,
                    };
                    if let Some(t) = t
                        && let Some(idx) = self.target_idx(t)
                    {
                        // Re-assigning arms the drop flag again.
                        moves.remove(idx);
                    }
                }
            }
            Kind::Block { stmts, value } => {
                *has_cf = true;
                let mut declared = TargetSet::empty(self.n);
                for &st in self.body.items(*stmts) {
                    let mut su = TargetSet::empty(self.n);
                    self.collect_uses_and_moves(st, &mut su, moves, has_cf);
                    su.diff_with(&declared);
                    uses.union_with(&su);
                    if let Kind::Let { local, .. } = self.body.node(st).kind
                        && let Some(idx) = self.local_idx(local)
                    {
                        declared.insert(idx);
                        moves.remove(idx);
                    }
                }
                if let Some(v) = value {
                    let mut vu = TargetSet::empty(self.n);
                    self.collect_uses_and_moves(*v, &mut vu, moves, has_cf);
                    vu.diff_with(&declared);
                    uses.union_with(&vu);
                }
                moves.diff_with(&declared);
            }
            Kind::If { cond, then, otherwise } => {
                *has_cf = true;
                self.collect_uses_and_moves(*cond, uses, moves, has_cf);
                let mut tm = TargetSet::empty(self.n);
                self.collect_uses_and_moves(*then, uses, &mut tm, has_cf);
                if let Some(els) = otherwise {
                    let mut em = TargetSet::empty(self.n);
                    self.collect_uses_and_moves(*els, uses, &mut em, has_cf);
                    tm.intersect_with(&em);
                    moves.union_with(&tm);
                }
            }
            Kind::Scope { body, .. } => {
                *has_cf = true;
                // a `break` leaves past what comes after it: what the body moves is not moved on every way out, so it is
                // still dropped where the scope's value goes (the drop looks at whether it was)
                self.collect_uses_and_moves(*body, uses, &mut TargetSet::empty(self.n), has_cf);
            }
            Kind::While { cond, body, .. } => {
                *has_cf = true;
                if let Some(c) = cond {
                    self.collect_uses_and_moves(*c, uses, moves, has_cf);
                }
                let mut body_moves = TargetSet::empty(self.n);
                self.collect_uses_and_moves(*body, uses, &mut body_moves, has_cf);
            }
            Kind::Counted { var, start, end, body, .. } => {
                *has_cf = true;
                self.collect_uses_and_moves(*start, uses, moves, has_cf);
                self.collect_uses_and_moves(*end, uses, moves, has_cf);
                let mut bu = TargetSet::empty(self.n);
                let mut bm = TargetSet::empty(self.n);
                self.collect_uses_and_moves(*body, &mut bu, &mut bm, has_cf);
                if let Some(idx) = self.local_idx(*var) {
                    bu.remove(idx);
                }
                uses.union_with(&bu);
            }
            Kind::Parallel(pl) => {
                *has_cf = true;
                for ax in pl.axes.iter() {
                    self.collect_uses_and_moves(ax.start, uses, moves, has_cf);
                    self.collect_uses_and_moves(ax.end, uses, moves, has_cf);
                }
                let mut bu = TargetSet::empty(self.n);
                let mut bm = TargetSet::empty(self.n);
                self.collect_uses_and_moves(pl.body, &mut bu, &mut bm, has_cf);
                for &bl in pl.body_locals.iter() {
                    if let Some(idx) = self.local_idx(bl) {
                        bu.remove(idx);
                    }
                }
                uses.union_with(&bu);
            }
            Kind::Call { args, .. }
            | Kind::IndirectCall { args, .. }
            | Kind::MakeClosure { captures: args, .. }
            | Kind::CallClosure { args, .. } => {
                // the function value that is called is used by the call, as its arguments are: it is not dropped before it
                if let Kind::IndirectCall { callee, .. } = &self.body.node(id).kind {
                    self.collect_uses_and_moves(*callee, uses, moves, has_cf);
                }
                for a in self.body.args(*args) {
                    match a {
                        Arg::Value(v) => self.collect_uses_and_moves(*v, uses, moves, has_cf),
                        Arg::Place(p) => self.place_uses(*p, uses, moves, has_cf),
                        _ => {}
                    }
                }
            }
            Kind::OutlinedLoop(ol) => {
                if !matches!(ol.ret, super::core::OutlinedReturn::None) {
                    *has_cf = true;
                }
                for col in &ol.cols {
                    match col {
                        OutlinedCol::Invariant(Arg::Value(v)) => {
                            self.collect_uses_and_moves(*v, uses, moves, has_cf);
                        }
                        OutlinedCol::Invariant(Arg::Place(p)) => {
                            self.place_uses(*p, uses, moves, has_cf);
                        }
                        OutlinedCol::FieldOffset { root: OutlinedRoot::Local(l), .. } => {
                            if let Some(ti) = self.target_idx(DropTarget::Local(*l)) {
                                uses.insert(ti);
                            }
                        }
                        OutlinedCol::FieldOffset { root: OutlinedRoot::Param(p), .. } => {
                            if let Some(ti) = self.target_idx(DropTarget::Param(*p)) {
                                uses.insert(ti);
                            }
                        }
                        _ => {}
                    }
                }
            }
            Kind::DynCall { receiver, args, .. } => {
                self.collect_uses_and_moves(*receiver, uses, moves, has_cf);
                for a in self.body.args(*args) {
                    match a {
                        Arg::Value(v) => self.collect_uses_and_moves(*v, uses, moves, has_cf),
                        Arg::Place(p) => self.place_uses(*p, uses, moves, has_cf),
                        _ => {}
                    }
                }
            }
            Kind::Struct(items)
            | Kind::Tuple(items)
            | Kind::Array(items)
            | Kind::Variant { payload: items, .. }
            | Kind::CtBuiltin { args: items, .. } => {
                for &it in self.body.items(*items) {
                    self.collect_uses_and_moves(it, uses, moves, has_cf);
                }
            }
            Kind::Union { value: e, .. }
            | Kind::ArrayElem { base: e, .. }
            | Kind::Field { base: e, .. }
            | Kind::Deref(e)
            | Kind::AddrOf(e)
            | Kind::Element { base: e, .. }
            | Kind::Is { value: e, .. }
            | Kind::Payload { value: e, .. }
            | Kind::Not(e)
            | Kind::DynField { receiver: e, .. }
            | Kind::VTableMeta { vtable: e, .. }
            | Kind::DynUpcast { source: e, .. }
            | Kind::IntAssume(e)
            | Kind::IntBase(e)
            | Kind::IntHolds { val: e, .. } => {
                self.collect_uses_and_moves(*e, uses, moves, has_cf);
            }
            Kind::ArrayIndex { base: a, index: b }
            | Kind::Compare { a, b, .. }
            | Kind::GenOp { lhs: a, rhs: b, .. }
            | Kind::TypeCmp { lhs: a, rhs: b, .. }
            | Kind::KeyPathGet { base: a, kp: b } => {
                self.collect_uses_and_moves(*a, uses, moves, has_cf);
                self.collect_uses_and_moves(*b, uses, moves, has_cf);
            }
            Kind::KeyPathSet { place, kp, value } => {
                self.place_uses(*place, uses, moves, has_cf);
                self.collect_uses_and_moves(*kp, uses, moves, has_cf);
                self.collect_uses_and_moves(*value, uses, moves, has_cf);
            }
            Kind::SliceFromArray { array: Some(a), .. } => {
                self.collect_uses_and_moves(*a, uses, moves, has_cf);
            }
            Kind::VariadicSliceConcat { parts, .. } => {
                let items: SmallVec<[CoreId; 8]> = self.body.items(*parts).iter().copied().collect();
                for p in items {
                    self.collect_uses_and_moves(p, uses, moves, has_cf);
                }
            }
            Kind::MakeDyn { source, .. } => match source {
                DynSource::Place(p) => self.place_uses(*p, uses, moves, has_cf),
                DynSource::Value(v) => self.collect_uses_and_moves(*v, uses, moves, has_cf),
            },
            Kind::Ir { values, .. } => {
                for &(_, v) in values.iter() {
                    self.collect_uses_and_moves(v, uses, moves, has_cf);
                }
            }
            Kind::Assert { cond, msg, labels, .. } => {
                self.collect_uses_and_moves(*cond, uses, moves, has_cf);
                if let Some(m) = msg {
                    self.collect_uses_and_moves(*m, uses, moves, has_cf);
                }
                for lbl in labels.iter() {
                    if let AssertLabel::Value { val, .. } = lbl {
                        self.collect_uses_and_moves(*val, uses, moves, has_cf);
                    }
                }
            }
            Kind::Panic { msg: Some(m) } => {
                self.collect_uses_and_moves(*m, uses, moves, has_cf);
            }
            Kind::Yield(m) => {
                *has_cf = true;
                if let Some(m) = m {
                    self.collect_uses_and_moves(*m, uses, moves, has_cf);
                }
            }
            Kind::Return(m) => {
                *has_cf = true;
                if let Some(m) = m {
                    self.collect_uses_and_moves(*m, uses, moves, has_cf);
                }
            }
            Kind::Break { value: m, .. } => {
                *has_cf = true;
                if let Some(m) = m {
                    self.collect_uses_and_moves(*m, uses, moves, has_cf);
                }
            }
            Kind::Continue(_) | Kind::Unreachable => {
                *has_cf = true;
            }
            Kind::TypeInfoField { ty_expr: Some(e), .. } => {
                self.collect_uses_and_moves(*e, uses, moves, has_cf);
            }
            Kind::CtQuote(idx) => {
                for &(_, c, _) in &self.body.ct_quotes[*idx as usize].splices {
                    self.collect_uses_and_moves(c, uses, moves, has_cf);
                }
            }
            Kind::CtTokens(idx) => {
                for &(c, _) in &self.body.ct_token_quotes[*idx as usize].splices {
                    self.collect_uses_and_moves(c, uses, moves, has_cf);
                }
            }
            Kind::CtInterp(idx) => {
                for &(c, _) in &self.body.ct_interps[*idx as usize].args {
                    self.collect_uses_and_moves(c, uses, moves, has_cf);
                }
            }
            Kind::Unit
            | Kind::Int(_)
            | Kind::BigInt(_)
            | Kind::Real(_)
            | Kind::Bool(_)
            | Kind::Const(_)
            | Kind::Fold { .. }
            | Kind::TraitHolds { .. }
            | Kind::Bytes(_)
            | Kind::SliceFromArray { array: None, .. }
            | Kind::KeyPathOffset(_)
            | Kind::KeyPathInfo(_)
            | Kind::WitnessVTable { .. }
            | Kind::WitnessMethod { .. }
            | Kind::WitnessFieldOffset { .. }
            | Kind::WitnessLayout { .. }
            | Kind::MemberDropThunk { .. }
            | Kind::DropFn { .. }
            | Kind::Panic { msg: None }
            | Kind::Lifting { .. }
            | Kind::TypeInfoField { ty_expr: None, .. }
            | Kind::TypeInfo { .. } => {}
        }
    }

    fn place_uses(&self, p: Place, uses: &mut TargetSet, moves: &mut TargetSet, has_cf: &mut bool) {
        match p.root {
            Root::Local(l) => self.add_local_uses(l, uses),
            Root::Param(idx) => self.add_param_uses(idx, uses),
            Root::Global(_) => {}
            Root::Expr(e) => self.collect_uses_and_moves(e, uses, moves, has_cf),
        }
    }

    /// Removes from a loop's uses the targets declared inside it: each iteration has its own.
    fn remove_declared_in(&self, loop_id: LoopId, uses: &mut TargetSet) {
        for &(_, start, end) in self.facts.in_loop.iter().filter(|(id, ..)| *id == loop_id) {
            for idx in start..end {
                uses.remove(idx as usize);
            }
        }
    }

    /// Emits `Kind::Drop` nodes for every target in `set` in reverse creation order (LIFO).
    fn emit_drops(&mut self, set: &TargetSet, at: NodeId, out: &mut SmallVec<[CoreId; 8]>) {
        let unit = self.unit();
        for idx in set.iter_rev() {
            let (target, ty) = self.targets[idx];
            out.push(self.push_node(Kind::Drop { target, ty }, unit, at));
        }
    }

    /// Prepends `Kind::Drop` nodes for `set` before `node`, preserving `node`'s result type.
    fn prepend_drops(&mut self, node: CoreId, set: &TargetSet, at: NodeId) -> CoreId {
        if set.is_empty() {
            return node;
        }
        let ty = self.body.node(node).ty;
        let unit = self.unit();
        let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
        self.emit_drops(set, at, &mut stmts);
        if let Kind::Block { stmts: inner, value } = self.body.node(node).kind {
            stmts.extend_from_slice(self.body.items(inner));
            let range = self.push_items(&stmts);
            self.push_node(Kind::Block { stmts: range, value }, ty, at)
        } else if ty == unit || ty == self.s.types.never() {
            stmts.push(node);
            let range = self.push_items(&stmts);
            self.push_node(Kind::Block { stmts: range, value: None }, ty, at)
        } else {
            let range = self.push_items(&stmts);
            self.push_node(Kind::Block { stmts: range, value: Some(node) }, ty, at)
        }
    }

    /// Appends `Kind::Drop` nodes for `set` after `node`, preserving `node`'s value in a hidden temp if non-unit.
    fn append_drops(&mut self, node: CoreId, set: &TargetSet, at: NodeId) -> CoreId {
        if set.is_empty() {
            return node;
        }
        let ty = self.body.node(node).ty;
        let unit = self.unit();
        let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
        let value = if ty != unit && ty != self.s.types.never() {
            let tmp = self.hidden_temp(at, ty);
            stmts.push(self.push_node(Kind::Let { local: tmp, value: node }, unit, at));
            Some(self.push_node(Kind::Local(tmp), ty, at))
        } else {
            stmts.push(node);
            None
        };
        self.emit_drops(set, at, &mut stmts);
        let range = self.push_items(&stmts);
        self.push_node(Kind::Block { stmts: range, value }, ty, at)
    }

    #[inline]
    fn is_control_flow(&self, id: CoreId) -> bool {
        matches!(
            self.body.node(id).kind,
            Kind::Block { .. }
                | Kind::If { .. }
                | Kind::IfAlive { .. }
                | Kind::Scope { .. }
                | Kind::While { .. }
                | Kind::Counted { .. }
                | Kind::Parallel(_)
                | Kind::Return(_)
            | Kind::Yield(_)
                | Kind::Break { .. }
                | Kind::Continue(_)
                | Kind::Unreachable
        )
    }

    /// Rewrites nested control-flow sub-expressions inside a flat expression/statement `id`,
    /// preserving outer targets in `keep_live` so sub-expressions never drop values still needed
    /// by sibling operands of `id`.
    fn process_nested_in_flat(&mut self, id: CoreId, keep_live: &TargetSet) {
        let kind = self.body.node(id).kind.clone();
        match kind {
            Kind::Call { f, args } => {
                let mut new_args: SmallVec<[Arg; 6]> = self.body.args(args).iter().copied().collect();
                let mut changed = false;
                for a in &mut new_args {
                    if let Arg::Value(v) = a {
                        let v2 = self.process_subexpr(*v, keep_live);
                        if v2 != *v {
                            *v = v2;
                            changed = true;
                        }
                    } else if let Arg::Place(p) = a
                        && let Root::Expr(e) = p.root
                    {
                        let e2 = self.process_subexpr(e, keep_live);
                        if e2 != e {
                            p.root = Root::Expr(e2);
                            changed = true;
                        }
                    }
                }
                if changed {
                    let start = self.body.args.len() as u32;
                    self.body.args.extend_from_slice(&new_args);
                    let range = CoreRange { start, len: new_args.len() as u32 };
                    self.body.nodes[id.0 as usize].kind = Kind::Call { f, args: range };
                }
            }
            Kind::IndirectCall { callee, args } => {
                let c2 = self.process_subexpr(callee, keep_live);
                let mut new_args: SmallVec<[Arg; 6]> = self.body.args(args).iter().copied().collect();
                let mut changed = c2 != callee;
                for a in &mut new_args {
                    if let Arg::Value(v) = a {
                        let v2 = self.process_subexpr(*v, keep_live);
                        if v2 != *v {
                            *v = v2;
                            changed = true;
                        }
                    } else if let Arg::Place(p) = a
                        && let Root::Expr(e) = p.root
                    {
                        let e2 = self.process_subexpr(e, keep_live);
                        if e2 != e {
                            p.root = Root::Expr(e2);
                            changed = true;
                        }
                    }
                }
                if changed {
                    let start = self.body.args.len() as u32;
                    self.body.args.extend_from_slice(&new_args);
                    let range = CoreRange { start, len: new_args.len() as u32 };
                    self.body.nodes[id.0 as usize].kind = Kind::IndirectCall { callee: c2, args: range };
                }
            }
            Kind::DynCall { receiver, trait_entity, slot, args, outs } => {
                let r2 = self.process_subexpr(receiver, keep_live);
                let mut new_args: SmallVec<[Arg; 6]> = self.body.args(args).iter().copied().collect();
                let mut changed = r2 != receiver;
                for a in &mut new_args {
                    if let Arg::Value(v) = a {
                        let v2 = self.process_subexpr(*v, keep_live);
                        if v2 != *v {
                            *v = v2;
                            changed = true;
                        }
                    } else if let Arg::Place(p) = a
                        && let Root::Expr(e) = p.root
                    {
                        let e2 = self.process_subexpr(e, keep_live);
                        if e2 != e {
                            p.root = Root::Expr(e2);
                            changed = true;
                        }
                    }
                }
                if changed {
                    let start = self.body.args.len() as u32;
                    self.body.args.extend_from_slice(&new_args);
                    let range = CoreRange { start, len: new_args.len() as u32 };
                    self.body.nodes[id.0 as usize].kind =
                        Kind::DynCall { receiver: r2, trait_entity, slot, args: range, outs };
                }
            }
            Kind::MakeClosure { closure, captures } | Kind::CallClosure { closure, args: captures } => {
                let is_call = matches!(kind, Kind::CallClosure { .. });
                let mut new_caps: SmallVec<[Arg; 6]> = self.body.args(captures).iter().copied().collect();
                let mut changed = false;
                for a in &mut new_caps {
                    if let Arg::Value(v) = a {
                        let v2 = self.process_subexpr(*v, keep_live);
                        if v2 != *v {
                            *v = v2;
                            changed = true;
                        }
                    } else if let Arg::Place(p) = a
                        && let Root::Expr(e) = p.root
                    {
                        let e2 = self.process_subexpr(e, keep_live);
                        if e2 != e {
                            p.root = Root::Expr(e2);
                            changed = true;
                        }
                    }
                }
                if changed {
                    let start = self.body.args.len() as u32;
                    self.body.args.extend_from_slice(&new_caps);
                    let range = CoreRange { start, len: new_caps.len() as u32 };
                    self.body.nodes[id.0 as usize].kind = if is_call {
                        Kind::CallClosure { closure, args: range }
                    } else {
                        Kind::MakeClosure { closure, captures: range }
                    };
                }
            }
            Kind::Struct(items) => {
                let mut list: SmallVec<[CoreId; 6]> = self.body.items(items).iter().copied().collect();
                let mut changed = false;
                for it in &mut list {
                    let it2 = self.process_subexpr(*it, keep_live);
                    if it2 != *it {
                        *it = it2;
                        changed = true;
                    }
                }
                if changed {
                    let range = self.push_items(&list);
                    self.body.nodes[id.0 as usize].kind = Kind::Struct(range);
                }
            }
            Kind::Tuple(items) => {
                let mut list: SmallVec<[CoreId; 6]> = self.body.items(items).iter().copied().collect();
                let mut changed = false;
                for it in &mut list {
                    let it2 = self.process_subexpr(*it, keep_live);
                    if it2 != *it {
                        *it = it2;
                        changed = true;
                    }
                }
                if changed {
                    let range = self.push_items(&list);
                    self.body.nodes[id.0 as usize].kind = Kind::Tuple(range);
                }
            }
            Kind::Array(items) => {
                let mut list: SmallVec<[CoreId; 6]> = self.body.items(items).iter().copied().collect();
                let mut changed = false;
                for it in &mut list {
                    let it2 = self.process_subexpr(*it, keep_live);
                    if it2 != *it {
                        *it = it2;
                        changed = true;
                    }
                }
                if changed {
                    let range = self.push_items(&list);
                    self.body.nodes[id.0 as usize].kind = Kind::Array(range);
                }
            }
            Kind::Variant { index, payload } => {
                let mut list: SmallVec<[CoreId; 6]> = self.body.items(payload).iter().copied().collect();
                let mut changed = false;
                for it in &mut list {
                    let it2 = self.process_subexpr(*it, keep_live);
                    if it2 != *it {
                        *it = it2;
                        changed = true;
                    }
                }
                if changed {
                    let range = self.push_items(&list);
                    self.body.nodes[id.0 as usize].kind = Kind::Variant { index, payload: range };
                }
            }
            Kind::Assign { mut place, value } => {
                let v2 = self.process_subexpr(value, keep_live);
                let mut changed = v2 != value;
                if let Root::Expr(e) = place.root {
                    let e2 = self.process_subexpr(e, keep_live);
                    if e2 != e {
                        place.root = Root::Expr(e2);
                        changed = true;
                    }
                }
                if changed {
                    self.body.nodes[id.0 as usize].kind = Kind::Assign { place, value: v2 };
                }
            }
            Kind::Union { field, value } => {
                let v2 = self.process_subexpr(value, keep_live);
                if v2 != value {
                    self.body.nodes[id.0 as usize].kind = Kind::Union { field, value: v2 };
                }
            }
            Kind::Field { base, name } => {
                let b2 = self.process_subexpr(base, keep_live);
                if b2 != base {
                    self.body.nodes[id.0 as usize].kind = Kind::Field { base: b2, name };
                }
            }
            Kind::Element { base, index } => {
                let b2 = self.process_subexpr(base, keep_live);
                if b2 != base {
                    self.body.nodes[id.0 as usize].kind = Kind::Element { base: b2, index };
                }
            }
            Kind::ArrayElem { base, index } => {
                let b2 = self.process_subexpr(base, keep_live);
                if b2 != base {
                    self.body.nodes[id.0 as usize].kind = Kind::ArrayElem { base: b2, index };
                }
            }
            Kind::ArrayIndex { base, index } => {
                let b2 = self.process_subexpr(base, keep_live);
                let i2 = self.process_subexpr(index, keep_live);
                if b2 != base || i2 != index {
                    self.body.nodes[id.0 as usize].kind = Kind::ArrayIndex { base: b2, index: i2 };
                }
            }
            Kind::Deref(e) => {
                let e2 = self.process_subexpr(e, keep_live);
                if e2 != e {
                    self.body.nodes[id.0 as usize].kind = Kind::Deref(e2);
                }
            }
            Kind::AddrOf(e) => {
                let e2 = self.process_subexpr(e, keep_live);
                if e2 != e {
                    self.body.nodes[id.0 as usize].kind = Kind::AddrOf(e2);
                }
            }
            Kind::Is { value, index } => {
                let v2 = self.process_subexpr(value, keep_live);
                if v2 != value {
                    self.body.nodes[id.0 as usize].kind = Kind::Is { value: v2, index };
                }
            }
            Kind::Payload { value, index, field } => {
                let v2 = self.process_subexpr(value, keep_live);
                if v2 != value {
                    self.body.nodes[id.0 as usize].kind = Kind::Payload { value: v2, index, field };
                }
            }
            Kind::Not(e) => {
                let e2 = self.process_subexpr(e, keep_live);
                if e2 != e {
                    self.body.nodes[id.0 as usize].kind = Kind::Not(e2);
                }
            }
            Kind::Compare { op, a, b } => {
                let a2 = self.process_subexpr(a, keep_live);
                let b2 = self.process_subexpr(b, keep_live);
                if a2 != a || b2 != b {
                    self.body.nodes[id.0 as usize].kind = Kind::Compare { op, a: a2, b: b2 };
                }
            }
            Kind::GenOp { op, lhs, rhs } => {
                let l2 = self.process_subexpr(lhs, keep_live);
                let r2 = self.process_subexpr(rhs, keep_live);
                if l2 != lhs || r2 != rhs {
                    self.body.nodes[id.0 as usize].kind = Kind::GenOp { op, lhs: l2, rhs: r2 };
                }
            }
            Kind::Assert { cond, msg, loc, labels, clause, stripped } => {
                let c2 = self.process_subexpr(cond, keep_live);
                let m2 = msg.map(|m| self.process_subexpr(m, keep_live));
                if c2 != cond || m2 != msg {
                    self.body.nodes[id.0 as usize].kind = Kind::Assert { cond: c2, msg: m2, loc, labels, clause, stripped };
                }
            }
            Kind::MakeDyn { source, concrete, trait_entity, owned } => match source {
                DynSource::Value(v) => {
                    let v2 = self.process_subexpr(v, keep_live);
                    if v2 != v {
                        self.body.nodes[id.0 as usize].kind = Kind::MakeDyn {
                            source: DynSource::Value(v2),
                            concrete,
                            trait_entity,
                            owned,
                        };
                    }
                }
                DynSource::Place(mut p) => {
                    if let Root::Expr(e) = p.root {
                        let e2 = self.process_subexpr(e, keep_live);
                        if e2 != e {
                            p.root = Root::Expr(e2);
                            self.body.nodes[id.0 as usize].kind = Kind::MakeDyn {
                                source: DynSource::Place(p),
                                concrete,
                                trait_entity,
                                owned,
                            };
                        }
                    }
                }
            },
            Kind::SliceFromArray { array: Some(a), elem_ty, len } => {
                let a2 = self.process_subexpr(a, keep_live);
                if a2 != a {
                    self.body.nodes[id.0 as usize].kind =
                        Kind::SliceFromArray { array: Some(a2), elem_ty, len };
                }
            }
            Kind::VariadicSliceConcat { parts, elem_ty } => {
                let old: SmallVec<[CoreId; 8]> = self.body.items(parts).iter().copied().collect();
                let mut changed = false;
                let mut new_items: SmallVec<[CoreId; 8]> = SmallVec::with_capacity(old.len());
                for p in old {
                    let p2 = self.process_subexpr(p, keep_live);
                    if p2 != p {
                        changed = true;
                    }
                    new_items.push(p2);
                }
                if changed {
                    let range = self.push_items(&new_items);
                    self.body.nodes[id.0 as usize].kind = Kind::VariadicSliceConcat { parts: range, elem_ty };
                }
            }
            Kind::KeyPathGet { base, kp } => {
                let b2 = self.process_subexpr(base, keep_live);
                let k2 = self.process_subexpr(kp, keep_live);
                if b2 != base || k2 != kp {
                    self.body.nodes[id.0 as usize].kind = Kind::KeyPathGet { base: b2, kp: k2 };
                }
            }
            Kind::KeyPathSet { mut place, kp, value } => {
                let k2 = self.process_subexpr(kp, keep_live);
                let v2 = self.process_subexpr(value, keep_live);
                let mut changed = k2 != kp || v2 != value;
                if let Root::Expr(e) = place.root {
                    let e2 = self.process_subexpr(e, keep_live);
                    if e2 != e {
                        place.root = Root::Expr(e2);
                        changed = true;
                    }
                }
                if changed {
                    self.body.nodes[id.0 as usize].kind = Kind::KeyPathSet { place, kp: k2, value: v2 };
                }
            }
            Kind::DynField { receiver, trait_entity, slot } => {
                let r2 = self.process_subexpr(receiver, keep_live);
                if r2 != receiver {
                    self.body.nodes[id.0 as usize].kind = Kind::DynField { receiver: r2, trait_entity, slot };
                }
            }
            Kind::VTableMeta { vtable, slot } => {
                let v2 = self.process_subexpr(vtable, keep_live);
                if v2 != vtable {
                    self.body.nodes[id.0 as usize].kind = Kind::VTableMeta { vtable: v2, slot };
                }
            }
            Kind::DynUpcast { source, sub_trait, super_trait, slot } => {
                let s2 = self.process_subexpr(source, keep_live);
                if s2 != source {
                    self.body.nodes[id.0 as usize].kind = Kind::DynUpcast { source: s2, sub_trait, super_trait, slot };
                }
            }
            Kind::Panic { msg: Some(m) } => {
                let m2 = self.process_subexpr(m, keep_live);
                if m2 != m {
                    self.body.nodes[id.0 as usize].kind = Kind::Panic { msg: Some(m2) };
                }
            }
            Kind::IntAssume(e) => {
                let e2 = self.process_subexpr(e, keep_live);
                if e2 != e {
                    self.body.nodes[id.0 as usize].kind = Kind::IntAssume(e2);
                }
            }
            Kind::IntBase(e) => {
                let e2 = self.process_subexpr(e, keep_live);
                if e2 != e {
                    self.body.nodes[id.0 as usize].kind = Kind::IntBase(e2);
                }
            }
            Kind::IntHolds { ty_node, val } => {
                let v2 = self.process_subexpr(val, keep_live);
                if v2 != val {
                    self.body.nodes[id.0 as usize].kind = Kind::IntHolds { ty_node, val: v2 };
                }
            }
            Kind::TypeCmp { lhs, rhs, eq } => {
                let l2 = self.process_subexpr(lhs, keep_live);
                let r2 = self.process_subexpr(rhs, keep_live);
                if l2 != lhs || r2 != rhs {
                    self.body.nodes[id.0 as usize].kind = Kind::TypeCmp { lhs: l2, rhs: r2, eq };
                }
            }
            Kind::CtBuiltin { op, args } => {
                let mut list: SmallVec<[CoreId; 6]> = self.body.items(args).iter().copied().collect();
                let mut changed = false;
                for it in &mut list {
                    let it2 = self.process_subexpr(*it, keep_live);
                    if it2 != *it {
                        *it = it2;
                        changed = true;
                    }
                }
                if changed {
                    let range = self.push_items(&list);
                    self.body.nodes[id.0 as usize].kind = Kind::CtBuiltin { op, args: range };
                }
            }
            Kind::TypeInfoField { ty_node, ty_expr: Some(e), field } => {
                let e2 = self.process_subexpr(e, keep_live);
                if e2 != e {
                    self.body.nodes[id.0 as usize].kind =
                        Kind::TypeInfoField { ty_node, ty_expr: Some(e2), field };
                }
            }
            Kind::Ir { file, form, mut values, types, attrs, spreads, strict } => {
                let mut changed = false;
                for (_, v) in values.iter_mut() {
                    let v2 = self.process_subexpr(*v, keep_live);
                    if v2 != *v {
                        *v = v2;
                        changed = true;
                    }
                }
                if changed {
                    self.body.nodes[id.0 as usize].kind =
                        Kind::Ir { file, form, values, types, attrs, spreads, strict };
                }
            }
            Kind::Unit
            | Kind::Int(_)
            | Kind::BigInt(_)
            | Kind::Real(_)
            | Kind::Bool(_)
            | Kind::Const(_)
            | Kind::Fold { .. }
            | Kind::TraitHolds { .. }
            | Kind::CtQuote(_)
            | Kind::CtTokens(_)
            | Kind::CtInterp(_)
            | Kind::Bytes(_)
            | Kind::Local(_)
            | Kind::Global(_)
            | Kind::Param(_)
            | Kind::SliceFromArray { array: None, .. }
            | Kind::KeyPathOffset(_)
            | Kind::KeyPathInfo(_)
            | Kind::WitnessVTable { .. }
            | Kind::WitnessMethod { .. }
            | Kind::WitnessFieldOffset { .. }
            | Kind::WitnessLayout { .. }
            | Kind::MemberDropThunk { .. }
            | Kind::DropFn { .. }
            | Kind::Panic { msg: None }
            | Kind::Lifting { .. }
            | Kind::TypeInfoField { ty_expr: None, .. }
            | Kind::TypeInfo { .. }
            | Kind::Drop { .. }
            | Kind::MarkMoved(_) | Kind::Undefined(_)
            | Kind::Let { .. }
            | Kind::Block { .. }
            | Kind::Scope { .. }
            | Kind::If { .. }
            | Kind::IfAlive { .. }
            | Kind::While { .. }
            | Kind::Counted { .. }
            | Kind::Parallel(_)
            | Kind::Break { .. }
            | Kind::Continue(_)
            | Kind::Return(_)
            | Kind::Yield(_)
            | Kind::OutlinedLoop(_)
            | Kind::Unreachable => {}
        }
    }

    fn process_subexpr(&mut self, id: CoreId, keep_live: &TargetSet) -> CoreId {
        if self.is_control_flow(id) {
            self.process_node(id, keep_live, false).0
        } else {
            self.process_nested_in_flat(id, keep_live);
            id
        }
    }

    /// Backward structured liveness & last-use drop placement.
    /// Returns `(rewritten_node, live_before, is_unreachable)`.
    fn process_node(&mut self, id: CoreId, live_after: &TargetSet, after_unreach: bool) -> (CoreId, TargetSet, bool) {
        let at = self.body.node(id).at;
        let ty = self.body.node(id).ty;
        let kind = self.body.node(id).kind.clone();
        match kind {
            Kind::Unreachable => (id, TargetSet::empty(self.n), true),

            Kind::Return(val) => {
                // a pinned value outlives its last use: it lives to here, and is dropped before the function is left
                let empty = self.pinned_open.clone();
                let Some(v) = val else {
                    if empty.is_empty() {
                        return (id, empty, false);
                    }
                    let unit = self.unit();
                    let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
                    self.emit_drops(&empty, at, &mut stmts);
                    stmts.push(self.push_node(Kind::Return(None), unit, at));
                    let range = self.push_items(&stmts);
                    let blk = self.push_node(Kind::Block { stmts: range, value: None }, unit, at);
                    return (blk, empty, false);
                };
                if self.is_control_flow(v) {
                    let (v2, v_live, _) = self.process_node(v, &empty, false);
                    // what stays pinned is dropped once the value is made, unless making it moved it away
                    let mut uses = TargetSet::empty(self.n);
                    let mut moves = TargetSet::empty(self.n);
                    self.collect_uses_and_moves(v2, &mut uses, &mut moves, &mut false);
                    let dying = empty.diff(&moves);
                    let vty = self.body.node(v2).ty;
                    if dying.is_empty() || vty == self.s.types.never() {
                        if v2 != v {
                            self.body.nodes[id.0 as usize].kind = Kind::Return(Some(v2));
                        }
                        return (id, v_live, false);
                    }
                    let unit = self.unit();
                    let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
                    let ret_val = if vty != unit {
                        let tmp = self.hidden_temp(at, vty);
                        stmts.push(self.push_node(Kind::Let { local: tmp, value: v2 }, unit, at));
                        Some(self.push_node(Kind::Local(tmp), vty, at))
                    } else {
                        stmts.push(v2);
                        None
                    };
                    self.emit_drops(&dying, at, &mut stmts);
                    stmts.push(self.push_node(Kind::Return(ret_val), unit, at));
                    let range = self.push_items(&stmts);
                    let blk = self.push_node(Kind::Block { stmts: range, value: None }, unit, at);
                    return (blk, v_live, false);
                }
                let mut v_uses = TargetSet::empty(self.n);
                let mut v_moves = TargetSet::empty(self.n);
                let mut has_cf = false;
                self.collect_uses_and_moves(v, &mut v_uses, &mut v_moves, &mut has_cf);
                v_uses.union_with(&empty);
                if has_cf {
                    self.process_nested_in_flat(v, &v_uses);
                }
                let dying = v_uses.diff(&v_moves);
                if dying.is_empty() {
                    return (id, v_uses, false);
                }
                let unit = self.unit();
                let vty = self.body.node(v).ty;
                let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
                let ret_val = if vty != unit && vty != self.s.types.never() {
                    let tmp = self.hidden_temp(at, vty);
                    stmts.push(self.push_node(Kind::Let { local: tmp, value: v }, unit, at));
                    Some(self.push_node(Kind::Local(tmp), vty, at))
                } else {
                    stmts.push(v);
                    None
                };
                self.emit_drops(&dying, at, &mut stmts);
                stmts.push(self.push_node(Kind::Return(ret_val), unit, at));
                let range = self.push_items(&stmts);
                let blk = self.push_node(Kind::Block { stmts: range, value: None }, unit, at);
                (blk, v_uses, false)
            }

            Kind::Break { to, value } => {
                let brk_live = self
                    .exits
                    .get(&to)
                    .map(|(b, _)| b.clone())
                    .unwrap_or_else(|| TargetSet::empty(self.n));
                let Some(v) = value else {
                    return (id, brk_live, false);
                };
                if self.is_control_flow(v) {
                    let (v2, v_live, _) = self.process_node(v, &brk_live, false);
                    if v2 != v {
                        self.body.nodes[id.0 as usize].kind = Kind::Break { to, value: Some(v2) };
                    }
                    return (id, v_live, false);
                }
                let mut v_uses = TargetSet::empty(self.n);
                let mut v_moves = TargetSet::empty(self.n);
                let mut has_cf = false;
                self.collect_uses_and_moves(v, &mut v_uses, &mut v_moves, &mut has_cf);
                let mut dying = v_uses.clone();
                dying.diff_with(&brk_live);
                dying.diff_with(&v_moves);
                let mut keep = brk_live;
                keep.union_with(&v_uses);
                if has_cf {
                    self.process_nested_in_flat(v, &keep);
                }
                if dying.is_empty() {
                    return (id, keep, false);
                }
                let unit = self.unit();
                let vty = self.body.node(v).ty;
                let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
                let brk_val = if vty != unit && vty != self.s.types.never() {
                    let tmp = self.hidden_temp(at, vty);
                    stmts.push(self.push_node(Kind::Let { local: tmp, value: v }, unit, at));
                    Some(self.push_node(Kind::Local(tmp), vty, at))
                } else {
                    stmts.push(v);
                    None
                };
                self.emit_drops(&dying, at, &mut stmts);
                stmts.push(self.push_node(Kind::Break { to, value: brk_val }, unit, at));
                let range = self.push_items(&stmts);
                let blk = self.push_node(Kind::Block { stmts: range, value: None }, unit, at);
                (blk, keep, false)
            }

            Kind::Continue(to) => {
                let cont_live = self
                    .exits
                    .get(&to)
                    .map(|(_, c)| c.clone())
                    .unwrap_or_else(|| TargetSet::empty(self.n));
                (id, cont_live, false)
            }

            Kind::Scope { id: loop_id, body } => {
                let prev = self.exits.insert(loop_id, (live_after.clone(), TargetSet::empty(self.n)));
                let (body2, live_before, unreach) = self.process_node(body, live_after, after_unreach);
                if let Some(p) = prev {
                    self.exits.insert(loop_id, p);
                } else {
                    self.exits.remove(&loop_id);
                }
                if body2 != body {
                    self.body.nodes[id.0 as usize].kind = Kind::Scope { id: loop_id, body: body2 };
                }
                (id, live_before, unreach)
            }

            Kind::IfAlive { target, body } => {
                let (mut body2, live_body, body_unreach) = self.process_node(body, live_after, after_unreach);
                let live_skip = live_after.clone();
                let live_before = if !body_unreach && !after_unreach {
                    let drop_in_body = live_skip.diff(&live_body);
                    if !drop_in_body.is_empty() {
                        body2 = self.prepend_drops(body2, &drop_in_body, at);
                    }
                    live_body.union(&live_skip)
                } else if body_unreach {
                    live_skip
                } else {
                    live_body
                };
                self.body.nodes[id.0 as usize].kind = Kind::IfAlive { target, body: body2 };
                (id, live_before, body_unreach && after_unreach)
            }

            Kind::If { cond, then, otherwise } => {
                let (mut then2, live_then, then_unreach) = self.process_node(then, live_after, after_unreach);
                let (mut else2, live_else, else_unreach) = match otherwise {
                    Some(els) => {
                        let (e2, le, eu) = self.process_node(els, live_after, after_unreach);
                        (Some(e2), le, eu)
                    }
                    None => (None, live_after.clone(), after_unreach),
                };

                let live_branches = match (then_unreach, else_unreach) {
                    (false, false) => {
                        let drop_in_else = live_then.diff(&live_else);
                        let drop_in_then = live_else.diff(&live_then);
                        if !drop_in_then.is_empty() {
                            then2 = self.prepend_drops(then2, &drop_in_then, at);
                        }
                        if !drop_in_else.is_empty() {
                            else2 = Some(match else2 {
                                Some(els) => self.prepend_drops(els, &drop_in_else, at),
                                None => {
                                    let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
                                    self.emit_drops(&drop_in_else, at, &mut stmts);
                                    let range = self.push_items(&stmts);
                                    self.push_node(Kind::Block { stmts: range, value: None }, self.unit(), at)
                                }
                            });
                        }
                        live_then.union(&live_else)
                    }
                    (true, false) => live_else,
                    (false, true) => live_then,
                    (true, true) => TargetSet::empty(self.n),
                };

                let (cond2, live_before, dying_after_cond) = if self.is_control_flow(cond) {
                    let (c2, lc, _) = self.process_node(cond, &live_branches, false);
                    (c2, lc, TargetSet::empty(self.n))
                } else {
                    let mut cu = TargetSet::empty(self.n);
                    let mut cm = TargetSet::empty(self.n);
                    let mut has_cf = false;
                    self.collect_uses_and_moves(cond, &mut cu, &mut cm, &mut has_cf);
                    let mut dying = cu.clone();
                    dying.diff_with(&live_branches);
                    dying.diff_with(&cm);
                    let mut keep = live_branches;
                    keep.union_with(&cu);
                    if has_cf {
                        self.process_nested_in_flat(cond, &keep);
                    }
                    (cond, keep, dying)
                };

                self.body.nodes[id.0 as usize].kind = Kind::If {
                    cond: cond2,
                    then: then2,
                    otherwise: else2,
                };
                if dying_after_cond.is_empty() {
                    return (id, live_before, then_unreach && else_unreach);
                }

                // Evaluate `cond2` into a scalar bool temp, drop values whose last use was `cond2`, then branch.
                let unit = self.unit();
                let cty = self.body.node(cond2).ty;
                let tmp = self.hidden_temp(at, cty);
                let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
                stmts.push(self.push_node(Kind::Let { local: tmp, value: cond2 }, unit, at));
                self.emit_drops(&dying_after_cond, at, &mut stmts);
                let cond_read = self.push_node(Kind::Local(tmp), cty, at);
                self.body.nodes[id.0 as usize].kind = Kind::If {
                    cond: cond_read,
                    then: then2,
                    otherwise: else2,
                };
                let value = if ty != unit && ty != self.s.types.never() {
                    Some(id)
                } else {
                    stmts.push(id);
                    None
                };
                let range = self.push_items(&stmts);
                let blk = self.push_node(Kind::Block { stmts: range, value }, ty, at);
                (blk, live_before, then_unreach && else_unreach)
            }

            Kind::While { id: loop_id, cond, body, exits } => {
                let mut loop_uses = TargetSet::empty(self.n);
                let mut dummy_moves = TargetSet::empty(self.n);
                let mut cond_cf = false;
                if let Some(c) = cond {
                    self.collect_uses_and_moves(c, &mut loop_uses, &mut dummy_moves, &mut cond_cf);
                }
                let mut body_cf = false;
                let mut body_uses = TargetSet::empty(self.n);
                self.collect_uses_and_moves(body, &mut body_uses, &mut dummy_moves, &mut body_cf);
                loop_uses.union_with(&body_uses);
                self.remove_declared_in(loop_id, &mut loop_uses);

                let dying_after_loop = loop_uses.diff(live_after);
                let header_live = live_after.union(&loop_uses);
                // what the condition binds (`while next() is .some(v)`) is read by the body, not yet dead after it
                let cond_live = header_live.union(&body_uses);

                let prev = self
                    .exits
                    .insert(loop_id, (header_live.clone(), header_live.clone()));
                let (body2, _, _) = self.process_node(body, &header_live, false);
                let cond2 = cond.map(|c| {
                    if self.is_control_flow(c) {
                        self.process_node(c, &cond_live, false).0
                    } else {
                        if cond_cf {
                            self.process_nested_in_flat(c, &cond_live);
                        }
                        c
                    }
                });
                if let Some(p) = prev {
                    self.exits.insert(loop_id, p);
                } else {
                    self.exits.remove(&loop_id);
                }

                self.body.nodes[id.0 as usize].kind = Kind::While {
                    id: loop_id,
                    cond: cond2,
                    body: body2,
                    exits,
                };
                let out = self.append_drops(id, &dying_after_loop, at);
                (out, header_live, false)
            }

            Kind::Counted { id: loop_id, var, start, end, step, inclusive, body, exits } => {
                let mut loop_uses = TargetSet::empty(self.n);
                let mut dummy_moves = TargetSet::empty(self.n);
                let mut body_cf = false;
                self.collect_uses_and_moves(body, &mut loop_uses, &mut dummy_moves, &mut body_cf);
                if let Some(idx) = self.local_idx(var) {
                    loop_uses.remove(idx);
                }
                self.remove_declared_in(loop_id, &mut loop_uses);

                let mut bound_uses = TargetSet::empty(self.n);
                let mut bound_moves = TargetSet::empty(self.n);
                let mut start_cf = false;
                let mut end_cf = false;
                self.collect_uses_and_moves(start, &mut bound_uses, &mut bound_moves, &mut start_cf);
                self.collect_uses_and_moves(end, &mut bound_uses, &mut bound_moves, &mut end_cf);

                let dying_after_loop = loop_uses.diff(live_after);
                let header_live = live_after.union(&loop_uses);
                let mut dying_after_bounds = bound_uses.clone();
                dying_after_bounds.diff_with(&header_live);
                dying_after_bounds.diff_with(&bound_moves);

                let prev = self
                    .exits
                    .insert(loop_id, (header_live.clone(), header_live.clone()));
                let (body2, _, _) = self.process_node(body, &header_live, false);
                if let Some(p) = prev {
                    self.exits.insert(loop_id, p);
                } else {
                    self.exits.remove(&loop_id);
                }

                let keep_bounds = header_live.union(&bound_uses);
                let start2 = if start_cf { self.process_subexpr(start, &keep_bounds) } else { start };
                let end2 = if end_cf { self.process_subexpr(end, &keep_bounds) } else { end };

                if dying_after_bounds.is_empty() {
                    self.body.nodes[id.0 as usize].kind = Kind::Counted {
                        id: loop_id,
                        var,
                        start: start2,
                        end: end2,
                        step,
                        inclusive,
                        body: body2,
                        exits,
                    };
                    let out = self.append_drops(id, &dying_after_loop, at);
                    (out, keep_bounds, false)
                } else {
                    // Bounds use a droppable value that isn't needed inside or after the loop:
                    // evaluate bounds first, drop the dead value before entering the loop.
                    let unit = self.unit();
                    let sty = self.body.node(start2).ty;
                    let ety = self.body.node(end2).ty;
                    let s_tmp = self.hidden_temp(at, sty);
                    let e_tmp = self.hidden_temp(at, ety);
                    let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
                    stmts.push(self.push_node(Kind::Let { local: s_tmp, value: start2 }, unit, at));
                    stmts.push(self.push_node(Kind::Let { local: e_tmp, value: end2 }, unit, at));
                    self.emit_drops(&dying_after_bounds, at, &mut stmts);
                    let s_read = self.push_node(Kind::Local(s_tmp), sty, at);
                    let e_read = self.push_node(Kind::Local(e_tmp), ety, at);
                    self.body.nodes[id.0 as usize].kind = Kind::Counted {
                        id: loop_id,
                        var,
                        start: s_read,
                        end: e_read,
                        step,
                        inclusive,
                        body: body2,
                        exits,
                    };
                    let loop_node = self.append_drops(id, &dying_after_loop, at);
                    let value = if ty != unit && ty != self.s.types.never() {
                        Some(loop_node)
                    } else {
                        stmts.push(loop_node);
                        None
                    };
                    let range = self.push_items(&stmts);
                    let blk = self.push_node(Kind::Block { stmts: range, value }, ty, at);
                    (blk, keep_bounds, false)
                }
            }

            Kind::Parallel(mut pl) => {
                let mut loop_uses = TargetSet::empty(self.n);
                let mut dummy_moves = TargetSet::empty(self.n);
                let mut dummy_cf = false;
                self.collect_uses_and_moves(pl.body, &mut loop_uses, &mut dummy_moves, &mut dummy_cf);
                for &bl in pl.body_locals.iter() {
                    if let Some(idx) = self.local_idx(bl) {
                        loop_uses.remove(idx);
                    }
                }
                let dying_after_loop = loop_uses.diff(live_after);
                let header_live = live_after.union(&loop_uses);
                pl.body = self.process_node(pl.body, &header_live, false).0;
                self.body.nodes[id.0 as usize].kind = Kind::Parallel(pl);
                let out = self.append_drops(id, &dying_after_loop, at);
                (out, header_live, false)
            }

            Kind::Block { stmts: stmt_range, value } => {
                let orig_stmts: SmallVec<[CoreId; 8]> = self.body.items(stmt_range).iter().copied().collect();

                // Locals declared inside this block cannot live past the end of the block, even if
                // flow-insensitive borrow deps link them to an outer variable (e.g. `f = { v.len() }`).
                let mut block_locals = TargetSet::empty(self.n);
                let mut pinned_here = TargetSet::empty(self.n);
                for &st in &orig_stmts {
                    if let Kind::Let { local, .. } = self.body.node(st).kind
                        && let Some(idx) = self.local_idx(local)
                    {
                        block_locals.insert(idx);
                        if self.pinned.contains(idx) {
                            pinned_here.insert(idx);
                        }
                    }
                }
                let live_after_block = live_after.diff(&block_locals);
                let pinned_dying = pinned_here.diff(&live_after_block);
                let mut live = live_after_block.union(&pinned_dying);
                let pinned_outer = self.pinned_open.clone();
                for &st in &orig_stmts {
                    if let Kind::Let { local, .. } = self.body.node(st).kind
                        && let Some(idx) = self.local_idx(local)
                        && self.pinned.contains(idx)
                    {
                        self.pinned_open.insert(idx);
                    }
                }

                // Process trailing block value first (backwards!).
                let mut new_value = value;
                let mut trailing_after: SmallVec<[CoreId; 8]> = SmallVec::new();
                if let Some(v) = value {
                    if self.is_control_flow(v) {
                        let (v2, v_live, _) = self.process_node(v, &live, after_unreach);
                        new_value = Some(v2);
                        live = v_live;
                    } else {
                        let mut vu = TargetSet::empty(self.n);
                        let mut vm = TargetSet::empty(self.n);
                        let mut has_cf = false;
                        self.collect_uses_and_moves(v, &mut vu, &mut vm, &mut has_cf);
                        let mut dying_v = vu.clone();
                        dying_v.diff_with(&live);
                        dying_v.diff_with(&vm);
                        live.union_with(&vu);
                        if has_cf {
                            self.process_nested_in_flat(v, &live);
                        }
                        if !dying_v.is_empty() || !pinned_dying.is_empty() {
                            let unit = self.unit();
                            let vty = self.body.node(v).ty;
                            let tmp = self.hidden_temp(at, vty);
                            trailing_after.push(self.push_node(Kind::Let { local: tmp, value: v }, unit, at));
                            dying_v.union_with(&pinned_dying);
                            self.emit_drops(&dying_v, at, &mut trailing_after);
                            new_value = Some(self.push_node(Kind::Local(tmp), vty, at));
                        }
                    }
                } else if !pinned_dying.is_empty() {
                    self.emit_drops(&pinned_dying, at, &mut trailing_after);
                }

                // Walk statements backwards, building `rev_stmts` in reverse order.
                let mut stmts_changed = !trailing_after.is_empty();
                let mut rev_stmts: Vec<CoreId> = Vec::with_capacity(orig_stmts.len() + trailing_after.len() + 4);
                for &st in trailing_after.iter().rev() {
                    rev_stmts.push(st);
                }

                let mut block_unreach = if value.is_some() { false } else { after_unreach };
                for &s in orig_stmts.iter().rev() {
                    let s_at = self.body.node(s).at;
                    match self.body.node(s).kind {
                        Kind::Let { local, value: rhs } => {
                            // walking backwards: a `return` before this statement has no such value to drop
                            if let Some(idx) = self.local_idx(local) {
                                self.pinned_open.remove(idx);
                            }
                            let mut dying = TargetSet::empty(self.n);
                            if let Some(idx) = self.local_idx(local) {
                                if !live.contains(idx) {
                                    dying.insert(idx);
                                }
                                live.remove(idx);
                            }

                            if self.is_control_flow(rhs) {
                                let (rhs2, mut rhs_live, rhs_unreach) = self.process_node(rhs, &live, block_unreach);
                                if let Some(idx) = self.local_idx(local) {
                                    rhs_live.remove(idx);
                                }
                                if rhs2 != rhs {
                                    self.body.nodes[s.0 as usize].kind = Kind::Let { local, value: rhs2 };
                                }
                                if !dying.is_empty() {
                                    stmts_changed = true;
                                    let mut drops: SmallVec<[CoreId; 8]> = SmallVec::new();
                                    self.emit_drops(&dying, s_at, &mut drops);
                                    for &d in drops.iter().rev() {
                                        rev_stmts.push(d);
                                    }
                                }
                                rev_stmts.push(s);
                                live = rhs_live;
                                block_unreach = rhs_unreach;
                            } else {
                                let mut ru = TargetSet::empty(self.n);
                                let mut rm = TargetSet::empty(self.n);
                                let mut has_cf = false;
                                self.collect_uses_and_moves(rhs, &mut ru, &mut rm, &mut has_cf);
                                // `local` is being declared here; flow-insensitive `local_deps` from later
                                // statements (e.g. `v.append(&tail)`) must not treat `local` as used by `rhs`.
                                if let Some(idx) = self.local_idx(local) {
                                    ru.remove(idx);
                                    rm.remove(idx);
                                }
                                let mut rhs_dying = ru.clone();
                                rhs_dying.diff_with(&live);
                                rhs_dying.diff_with(&rm);
                                dying.union_with(&rhs_dying);
                                live.union_with(&ru);
                                if has_cf {
                                    self.process_nested_in_flat(rhs, &live);
                                }
                                if !dying.is_empty() {
                                    stmts_changed = true;
                                    let mut drops: SmallVec<[CoreId; 8]> = SmallVec::new();
                                    self.emit_drops(&dying, s_at, &mut drops);
                                    for &d in drops.iter().rev() {
                                        rev_stmts.push(d);
                                    }
                                }
                                rev_stmts.push(s);
                            }
                        }

                        Kind::Assign { place, value: rhs } if place.fields.is_empty() => {
                            let target_opt = match place.root {
                                Root::Local(l) => Some(DropTarget::Local(l)),
                                Root::Param(p) => Some(DropTarget::Param(p)),
                                Root::Global(_) | Root::Expr(_) => None,
                            };
                            let owned_idx = target_opt.and_then(|t| self.target_idx(t));

                            if let (Some(target), Some(idx)) = (target_opt, owned_idx) {
                                stmts_changed = true;
                                // Whole-target reassignment:
                                // 1. If the newly assigned value is never used after, drop `target` right after.
                                // 2. Evaluate `rhs` into a hidden temp FIRST (so `x = f(x.id)` reads old `x`),
                                //    drop old `target`, then store the new value (re-arming `target`'s drop flag).
                                let mut post_drops: SmallVec<[CoreId; 8]> = SmallVec::new();
                                if !live.contains(idx) {
                                    let mut post_set = TargetSet::empty(self.n);
                                    post_set.insert(idx);
                                    self.emit_drops(&post_set, s_at, &mut post_drops);
                                }

                                // `target` IS live entering the old-value `Kind::Drop(target)` before the store!
                                let mut after_rhs_live = live.clone();
                                after_rhs_live.insert(idx);

                                let (rhs2, rhs_live, other_dying) = if self.is_control_flow(rhs) {
                                    let (r2, rl, _) = self.process_node(rhs, &after_rhs_live, false);
                                    (r2, rl, TargetSet::empty(self.n))
                                } else {
                                    let mut ru = TargetSet::empty(self.n);
                                    let mut rm = TargetSet::empty(self.n);
                                    let mut has_cf = false;
                                    self.collect_uses_and_moves(rhs, &mut ru, &mut rm, &mut has_cf);
                                    let mut dying = ru.clone();
                                    dying.diff_with(&after_rhs_live);
                                    dying.diff_with(&rm);
                                    let mut keep = after_rhs_live;
                                    keep.union_with(&ru);
                                    if has_cf {
                                        self.process_nested_in_flat(rhs, &keep);
                                    }
                                    (rhs, keep, dying)
                                };

                                let unit = self.unit();
                                let vty = self.body.node(rhs2).ty;
                                let tmp = self.hidden_temp(s_at, vty);
                                let mut seq: SmallVec<[CoreId; 8]> = SmallVec::new();
                                seq.push(self.push_node(Kind::Let { local: tmp, value: rhs2 }, unit, s_at));
                                seq.push(self.push_node(Kind::Drop { target, ty: place.ty }, unit, s_at));
                                let read = self.push_node(Kind::Local(tmp), vty, s_at);
                                seq.push(self.push_node(Kind::Assign { place, value: read }, unit, s_at));
                                self.emit_drops(&other_dying, s_at, &mut seq);
                                seq.extend(post_drops);

                                for &step in seq.iter().rev() {
                                    rev_stmts.push(step);
                                }
                                live = rhs_live;
                            } else {
                                // Non-droppable whole assignment: process like a flat statement.
                                let mut su = TargetSet::empty(self.n);
                                let mut sm = TargetSet::empty(self.n);
                                let mut has_cf = false;
                                self.collect_uses_and_moves(s, &mut su, &mut sm, &mut has_cf);
                                let mut dying = su.clone();
                                dying.diff_with(&live);
                                dying.diff_with(&sm);
                                live.union_with(&su);
                                if has_cf {
                                    self.process_nested_in_flat(s, &live);
                                }
                                if !dying.is_empty() {
                                    stmts_changed = true;
                                    let mut drops: SmallVec<[CoreId; 8]> = SmallVec::new();
                                    self.emit_drops(&dying, s_at, &mut drops);
                                    for &d in drops.iter().rev() {
                                        rev_stmts.push(d);
                                    }
                                }
                                rev_stmts.push(s);
                            }
                        }

                        _ if self.is_control_flow(s) => {
                            let (s2, s_live, s_unreach) = self.process_node(s, &live, block_unreach);
                            if s2 != s {
                                stmts_changed = true;
                            }
                            rev_stmts.push(s2);
                            live = s_live;
                            block_unreach = s_unreach;
                        }

                        _ => {
                            let mut su = TargetSet::empty(self.n);
                            let mut sm = TargetSet::empty(self.n);
                            let mut has_cf = false;
                            self.collect_uses_and_moves(s, &mut su, &mut sm, &mut has_cf);
                            let mut dying = su.clone();
                            dying.diff_with(&live);
                            dying.diff_with(&sm);
                            live.union_with(&su);
                            if has_cf {
                                self.process_nested_in_flat(s, &live);
                            }
                            if !dying.is_empty() {
                                stmts_changed = true;
                                let mut drops: SmallVec<[CoreId; 8]> = SmallVec::new();
                                self.emit_drops(&dying, s_at, &mut drops);
                                for &d in drops.iter().rev() {
                                    rev_stmts.push(d);
                                }
                            }
                            rev_stmts.push(s);
                        }
                    }
                }

                self.pinned_open = pinned_outer;
                if stmts_changed || new_value != value {
                    let new_range = if stmts_changed {
                        rev_stmts.reverse();
                        self.push_items(&rev_stmts)
                    } else {
                        stmt_range
                    };
                    self.body.nodes[id.0 as usize].kind = Kind::Block {
                        stmts: new_range,
                        value: new_value,
                    };
                }
                (id, live, block_unreach)
            }

            _ => {
                // Flat expression at top of a region (e.g. single-expression `if` arm).
                let mut eu = TargetSet::empty(self.n);
                let mut em = TargetSet::empty(self.n);
                let mut has_cf = false;
                self.collect_uses_and_moves(id, &mut eu, &mut em, &mut has_cf);
                let mut dying = eu.clone();
                dying.diff_with(live_after);
                dying.diff_with(&em);
                let keep = live_after.union(&eu);
                if has_cf {
                    self.process_nested_in_flat(id, &keep);
                }
                let out = self.append_drops(id, &dying, at);
                (out, keep, false)
            }
        }
    }
}
