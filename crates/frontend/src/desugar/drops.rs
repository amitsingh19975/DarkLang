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

use super::borrow::{self, Borrower};
use super::core::OutlinedLoop;
use super::place::{Operand, operands};
use super::core::{Arg, AssertLabel, Body, CoreId, CoreRange, DropTarget, Kind, LocalId, LoopId, Node, OutlinedCol, OutlinedRoot, Place, Root, ClosureBody};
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
    let (live_entry, unreach) = pass.process_node(root, &empty, false);

    // Any owned `move` parameter never used anywhere in the body drops immediately at function entry
    // in reverse parameter order (LIFO).
    if !unreach {
        let mut unused_params = TargetSet::empty(n);
        for (idx, &(target, _)) in owned_targets.iter().enumerate() {
            if matches!(target, DropTarget::Param(_)) && !live_entry.contains(idx) {
                unused_params.insert(idx);
            }
        }
        let at = pass.body.node(root).at;
        pass.prepend_drops(root, &unused_params, at);
    }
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

impl Borrower for DropPass<'_> {
    type Out = TargetSet;

    fn body(&self) -> &Body {
        self.body
    }

    fn carries(&self, id: CoreId) -> bool {
        self.is_borrow_carrying_ty(self.body.node(id).ty)
    }

    fn named(&self, id: CoreId, out: &mut TargetSet) -> bool {
        match self.body.node(id).kind {
            Kind::Local(l) => self.add_local_uses(l, out),
            Kind::Param(p) => self.add_param_uses(p, out),
            _ => return false,
        }
        true
    }

    fn lent(&self, arg: Arg, out: &mut TargetSet) {
        match arg {
            Arg::Value(v) => self.collect_any_target_refs(v, out),
            Arg::Place(p) => self.place_target_refs(p, out),
            _ => {}
        }
    }

    fn call(&self, id: CoreId, out: &mut TargetSet) {
        match self.body.node(id).kind {
            Kind::CallClosure { args, .. } => {
                for &arg in self.body.args(args) {
                    self.lent(arg, out);
                }
            }
            Kind::Call { args, .. } | Kind::IndirectCall { args, .. } if self.carries(id) => self.call_arg_sources(args, out),
            Kind::DynCall { receiver, args, .. } if self.carries(id) => {
                self.expr_borrow_sources(receiver, out);
                self.call_arg_sources(args, out);
            }
            _ => {}
        }
    }

    fn closure(&self, _closure: u32, captures: CoreRange, out: &mut TargetSet) {
        for &arg in self.body.args(captures) {
            self.lent(arg, out);
        }
    }

    fn exits(&self, id: LoopId) -> SmallVec<[CoreId; 4]> {
        self.breaks.iter().filter(|(to, _)| *to == id).map(|&(_, v)| v).collect()
    }

    fn address(&self, value: CoreId, out: &mut TargetSet) {
        self.collect_any_target_refs(value, out);
    }

    fn outlined(&self, outlined: &OutlinedLoop, out: &mut TargetSet) {
        for col in &outlined.cols {
            match col {
                OutlinedCol::Invariant(arg) => self.lent(*arg, out),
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
        borrow::sources(self, id, out);
    }

    /// The arguments of a call, any of which its result may view: what keeps a value alive errs on the side of keeping.
    fn call_arg_sources(&self, args: CoreRange, out: &mut TargetSet) {
        for a in self.body.args(args) {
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

    fn place_target_refs(&self, p: Place, out: &mut TargetSet) {
        match p.root {
            Root::Local(l) => self.add_local_uses(l, out),
            Root::Param(idx) => self.add_param_uses(idx, out),
            Root::Global(_) => {}
            Root::Expr(e) => self.collect_any_target_refs(e, out),
        }
    }

    fn collect_any_target_refs(&self, id: CoreId, out: &mut TargetSet) {
        self.collect_uses_and_moves(id, out, &mut TargetSet::empty(self.n));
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

        // a chain assigned against the order it is written takes a round for each link; the sets only grow, so this ends
        loop {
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
    fn collect_uses_and_moves(&self, id: CoreId, uses: &mut TargetSet, moves: &mut TargetSet) {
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
                self.add_target_uses(*target, uses);
                let mut bm = TargetSet::empty(self.n);
                self.collect_uses_and_moves(*body, uses, &mut bm);
            }
            Kind::Let { local, value } => {
                let mut inner_uses = TargetSet::empty(self.n);
                self.collect_uses_and_moves(*value, &mut inner_uses, moves);
                if let Some(idx) = self.local_idx(*local) {
                    inner_uses.remove(idx);
                    moves.remove(idx);
                }
                uses.union_with(&inner_uses);
            }
            Kind::Assign { place, value } => {
                self.collect_uses_and_moves(*value, uses, moves);
                self.place_uses(*place, uses, moves);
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
                let mut declared = TargetSet::empty(self.n);
                for &st in self.body.items(*stmts) {
                    let mut su = TargetSet::empty(self.n);
                    self.collect_uses_and_moves(st, &mut su, moves);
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
                    self.collect_uses_and_moves(*v, &mut vu, moves);
                    vu.diff_with(&declared);
                    uses.union_with(&vu);
                }
                moves.diff_with(&declared);
            }
            Kind::If { cond, then, otherwise } => {
                self.collect_uses_and_moves(*cond, uses, moves);
                let mut tm = TargetSet::empty(self.n);
                self.collect_uses_and_moves(*then, uses, &mut tm);
                if let Some(els) = otherwise {
                    let mut em = TargetSet::empty(self.n);
                    self.collect_uses_and_moves(*els, uses, &mut em);
                    tm.intersect_with(&em);
                    moves.union_with(&tm);
                }
            }
            Kind::Scope { body, .. } => {
                // a `break` leaves past what comes after it: what the body moves is not moved on every way out, so it is
                // still dropped where the scope's value goes (the drop looks at whether it was)
                self.collect_uses_and_moves(*body, uses, &mut TargetSet::empty(self.n));
            }
            Kind::While { cond, body, .. } => {
                if let Some(c) = cond {
                    self.collect_uses_and_moves(*c, uses, moves);
                }
                let mut body_moves = TargetSet::empty(self.n);
                self.collect_uses_and_moves(*body, uses, &mut body_moves);
            }
            Kind::Counted { var, start, end, body, .. } => {
                self.collect_uses_and_moves(*start, uses, moves);
                self.collect_uses_and_moves(*end, uses, moves);
                let mut bu = TargetSet::empty(self.n);
                let mut bm = TargetSet::empty(self.n);
                self.collect_uses_and_moves(*body, &mut bu, &mut bm);
                if let Some(idx) = self.local_idx(*var) {
                    bu.remove(idx);
                }
                uses.union_with(&bu);
            }
            Kind::Parallel(pl) => {
                for ax in pl.axes.iter() {
                    self.collect_uses_and_moves(ax.start, uses, moves);
                    self.collect_uses_and_moves(ax.end, uses, moves);
                }
                let mut bu = TargetSet::empty(self.n);
                let mut bm = TargetSet::empty(self.n);
                self.collect_uses_and_moves(pl.body, &mut bu, &mut bm);
                for &bl in pl.body_locals.iter() {
                    if let Some(idx) = self.local_idx(bl) {
                        bu.remove(idx);
                    }
                }
                uses.union_with(&bu);
            }
            Kind::OutlinedLoop(ol) => {
                for col in &ol.cols {
                    match col {
                        OutlinedCol::Invariant(Arg::Value(v)) => {
                            self.collect_uses_and_moves(*v, uses, moves);
                        }
                        OutlinedCol::Invariant(Arg::Place(p)) => {
                            self.place_uses(*p, uses, moves);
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
            Kind::KeyPathSet { place, kp, value } => {
                self.place_uses(*place, uses, moves);
                self.collect_uses_and_moves(*kp, uses, moves);
                self.collect_uses_and_moves(*value, uses, moves);
            }
            Kind::Assert { cond, msg, labels, .. } => {
                self.collect_uses_and_moves(*cond, uses, moves);
                if let Some(m) = msg {
                    self.collect_uses_and_moves(*m, uses, moves);
                }
                for lbl in labels.iter() {
                    if let AssertLabel::Value { val, .. } = lbl {
                        self.collect_uses_and_moves(*val, uses, moves);
                    }
                }
            }
            Kind::Panic { msg: Some(m) } => {
                self.collect_uses_and_moves(*m, uses, moves);
            }
            Kind::Yield(m) => {
                if let Some(m) = m {
                    self.collect_uses_and_moves(*m, uses, moves);
                }
            }
            Kind::Return(m) => {
                if let Some(m) = m {
                    self.collect_uses_and_moves(*m, uses, moves);
                }
            }
            Kind::Break { value: m, .. } => {
                if let Some(m) = m {
                    self.collect_uses_and_moves(*m, uses, moves);
                }
            }
            Kind::Continue(_) | Kind::Unreachable => {}
            Kind::CtQuote(idx) => {
                for &(_, c, _) in &self.body.ct_quotes[*idx as usize].splices {
                    self.collect_uses_and_moves(c, uses, moves);
                }
            }
            Kind::CtTokens(idx) => {
                for &(c, _) in &self.body.ct_token_quotes[*idx as usize].splices {
                    self.collect_uses_and_moves(c, uses, moves);
                }
            }
            Kind::CtInterp(idx) => {
                for &(c, _) in &self.body.ct_interps[*idx as usize].args {
                    self.collect_uses_and_moves(c, uses, moves);
                }
            }
            // (every other node only reads its operands)
            _ => {
                let mut list = SmallVec::new();
                operands(self.s, self.body, id, &mut list);
                for operand in list {
                    match operand {
                        Operand::Value(v, _) | Operand::Part(v) | Operand::Receiver(v) | Operand::Filled(v) => {
                            self.collect_uses_and_moves(v, uses, moves);
                        }
                        Operand::Place(p) | Operand::Written(p) | Operand::Lent(p) => self.place_uses(p, uses, moves),
                    }
                }
            }
        }
    }

    fn place_uses(&self, p: Place, uses: &mut TargetSet, moves: &mut TargetSet) {
        match p.root {
            Root::Local(l) => self.add_local_uses(l, uses),
            Root::Param(idx) => self.add_param_uses(idx, uses),
            Root::Global(_) => {}
            Root::Expr(e) => self.collect_uses_and_moves(e, uses, moves),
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

    /// Makes `id` drop `set` before it runs, keeping its type.
    fn prepend_drops(&mut self, id: CoreId, set: &TargetSet, at: NodeId) {
        if set.is_empty() {
            return;
        }
        let ty = self.body.node(id).ty;
        let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
        self.emit_drops(set, at, &mut stmts);
        let value = if let Kind::Block { stmts: inner, value } = self.body.node(id).kind {
            stmts.extend_from_slice(self.body.items(inner));
            value
        } else if ty == self.unit() || ty == self.s.types.never() {
            stmts.push(self.body.move_node(id));
            None
        } else {
            Some(self.body.move_node(id))
        };
        self.block(id, &stmts, value, ty, at);
    }

    /// Makes `id` drop `set` after it has run, its value (if any) held meanwhile.
    fn append_drops(&mut self, id: CoreId, set: &TargetSet, at: NodeId) {
        if set.is_empty() {
            return;
        }
        let ty = self.body.node(id).ty;
        let inner = self.body.move_node(id);
        let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
        let value = self.hold(inner, at, &mut stmts);
        self.emit_drops(set, at, &mut stmts);
        self.block(id, &stmts, value, ty, at);
    }

    /// Makes `id` the block of `stmts` that gives `value`.
    fn block(&mut self, id: CoreId, stmts: &[CoreId], value: Option<CoreId>, ty: TypeId, at: NodeId) {
        let stmts = self.push_items(stmts);
        self.body.nodes[id.0 as usize] = Node { kind: Kind::Block { stmts, value }, ty, at };
    }

    /// Runs `value` as a statement, so that what follows it can drop, and gives what reads its result (none: unit).
    fn hold(&mut self, value: CoreId, at: NodeId, stmts: &mut SmallVec<[CoreId; 8]>) -> Option<CoreId> {
        let ty = self.body.node(value).ty;
        if ty == self.unit() || ty == self.s.types.never() {
            stmts.push(value);
            return None;
        }
        let tmp = self.hidden_temp(at, ty);
        let unit = self.unit();
        stmts.push(self.push_node(Kind::Let { local: tmp, value }, unit, at));
        Some(self.push_node(Kind::Local(tmp), ty, at))
    }

    /// Makes `id` a `return` or `break` that drops `dying` once its value is made, on the way out.
    fn leave_with(&mut self, id: CoreId, value: Option<CoreId>, dying: &TargetSet, exit: impl FnOnce(Option<CoreId>) -> Kind) {
        let (unit, at) = (self.unit(), self.body.node(id).at);
        let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
        let read = value.and_then(|v| self.hold(v, at, &mut stmts));
        self.emit_drops(dying, at, &mut stmts);
        stmts.push(self.push_node(exit(read), unit, at));
        self.block(id, &stmts, None, unit, at);
    }

    /// An expression with no control flow of its own, `after` live once it has run: what dies with it, and what is live
    /// before it. `bound` is the local being given its value, which the expression does not use.
    fn flat(&mut self, id: CoreId, after: &TargetSet, bound: Option<usize>) -> (TargetSet, TargetSet) {
        let mut uses = TargetSet::empty(self.n);
        let mut moves = TargetSet::empty(self.n);
        self.collect_uses_and_moves(id, &mut uses, &mut moves);
        if let Some(idx) = bound {
            uses.remove(idx);
            moves.remove(idx);
        }
        let mut dying = uses.diff(after);
        dying.diff_with(&moves);
        let before = after.union(&uses);
        self.nested(id, &before);
        (dying, before)
    }

    /// `id` whichever it is: what is live before it, what is left to drop after it, and whether its end is never reached.
    fn value(&mut self, id: CoreId, after: &TargetSet, bound: Option<usize>, unreach: bool) -> (TargetSet, TargetSet, bool) {
        if self.is_control_flow(id) {
            let (before, unreach) = self.process_node(id, after, unreach);
            (before, TargetSet::empty(self.n), unreach)
        } else {
            let (dying, before) = self.flat(id, after, bound);
            (before, dying, unreach)
        }
    }

    /// Puts the drops of `set` after the next statement of a block that is built backwards.
    fn drops_after(&mut self, set: &TargetSet, at: NodeId, reversed: &mut Vec<CoreId>) -> bool {
        let mut drops: SmallVec<[CoreId; 8]> = SmallVec::new();
        self.emit_drops(set, at, &mut drops);
        reversed.extend(drops.into_iter().rev());
        !set.is_empty()
    }

    /// Runs `walk` with `break` and `continue` to `id` reaching code with these live sets.
    fn exiting<R>(&mut self, id: LoopId, out: &TargetSet, next: &TargetSet, walk: impl FnOnce(&mut Self) -> R) -> R {
        let outer = self.exits.insert(id, (out.clone(), next.clone()));
        let result = walk(self);
        match outer {
            Some(outer) => self.exits.insert(id, outer),
            None => self.exits.remove(&id),
        };
        result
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

    /// Places the drops of the control flow inside the flat expression `id`, keeping `keep_live` alive so that none of it
    /// drops what a sibling operand still needs.
    fn nested(&mut self, id: CoreId, keep_live: &TargetSet) {
        let through = |place: Place| match place.root {
            Root::Expr(e) => Some(e),
            _ => None,
        };
        let mut children: SmallVec<[CoreId; 8]> = SmallVec::new();
        match &self.body.node(id).kind {
            Kind::Assign { place, value } => children.extend([Some(*value), through(*place)].into_iter().flatten()),
            Kind::KeyPathSet { place, kp, value } => {
                children.extend([Some(*kp), Some(*value), through(*place)].into_iter().flatten())
            }
            Kind::Assert { cond, msg, .. } => children.extend([Some(*cond), *msg].into_iter().flatten()),
            Kind::Panic { msg } => children.extend(*msg),
            _ => {
                let mut list = SmallVec::new();
                operands(self.s, self.body, id, &mut list);
                children.extend(list.into_iter().filter_map(|operand| match operand {
                    Operand::Value(v, _) | Operand::Part(v) | Operand::Receiver(v) | Operand::Filled(v) => Some(v),
                    Operand::Place(p) | Operand::Written(p) | Operand::Lent(p) => through(p),
                }));
            }
        }
        for child in children {
            if self.is_control_flow(child) {
                self.process_node(child, keep_live, false);
            } else {
                self.nested(child, keep_live);
            }
        }
    }

    /// The target `place` is, where it is a whole value that is to be dropped.
    fn reassigned(&self, place: Place) -> Option<(DropTarget, usize)> {
        let target = match place.root {
            Root::Local(l) => DropTarget::Local(l),
            Root::Param(p) => DropTarget::Param(p),
            Root::Global(_) | Root::Expr(_) => return None,
        };
        place.fields.is_empty().then(|| self.target_idx(target))?.map(|idx| (target, idx))
    }

    /// Backward structured liveness & last-use drop placement.
    /// Returns `(rewritten_node, live_before, is_unreachable)`.
    fn process_node(&mut self, id: CoreId, live_after: &TargetSet, after_unreach: bool) -> (TargetSet, bool) {
        let at = self.body.node(id).at;
        let ty = self.body.node(id).ty;
        let kind = self.body.node(id).kind.clone();
        match kind {
            Kind::Unreachable => (TargetSet::empty(self.n), true),

            Kind::Return(val) => {
                // a pinned value outlives its last use: it lives to here, and is dropped before the function is left
                let pinned = self.pinned_open.clone();
                let Some(v) = val else {
                    if !pinned.is_empty() {
                        self.leave_with(id, None, &pinned, Kind::Return);
                    }
                    return (pinned, false);
                };
                if self.is_control_flow(v) {
                    let (live, _) = self.process_node(v, &pinned, false);
                    // what stays pinned is dropped once the value is made, unless making it moved it away
                    let mut uses = TargetSet::empty(self.n);
                    let mut moves = TargetSet::empty(self.n);
                    self.collect_uses_and_moves(v, &mut uses, &mut moves);
                    let dying = pinned.diff(&moves);
                    if !dying.is_empty() && self.body.node(v).ty != self.s.types.never() {
                        self.leave_with(id, Some(v), &dying, Kind::Return);
                    }
                    return (live, false);
                }
                let mut uses = TargetSet::empty(self.n);
                let mut moves = TargetSet::empty(self.n);
                self.collect_uses_and_moves(v, &mut uses, &mut moves);
                uses.union_with(&pinned);
                self.nested(v, &uses);
                // nothing runs after this: all that is live here dies here
                let dying = uses.diff(&moves);
                if !dying.is_empty() {
                    self.leave_with(id, Some(v), &dying, Kind::Return);
                }
                (uses, false)
            }

            Kind::Break { to, value } => {
                let out = self.exits.get(&to).map_or_else(|| TargetSet::empty(self.n), |(out, _)| out.clone());
                let Some(v) = value else {
                    return (out, false);
                };
                let (live, dying, _) = self.value(v, &out, None, false);
                if !dying.is_empty() {
                    self.leave_with(id, Some(v), &dying, |value| Kind::Break { to, value });
                }
                (live, false)
            }

            Kind::Continue(to) => {
                let cont_live = self
                    .exits
                    .get(&to)
                    .map(|(_, c)| c.clone())
                    .unwrap_or_else(|| TargetSet::empty(self.n));
                (cont_live, false)
            }

            Kind::Scope { id: loop_id, body } => {
                let none = TargetSet::empty(self.n);
                self.exiting(loop_id, live_after, &none, |this| this.process_node(body, live_after, after_unreach))
            }

            Kind::IfAlive { body, .. } => {
                let (live_body, body_unreach) = self.process_node(body, live_after, after_unreach);
                let live_before = if !body_unreach && !after_unreach {
                    self.prepend_drops(body, &live_after.diff(&live_body), at);
                    live_body.union(live_after)
                } else if body_unreach {
                    live_after.clone()
                } else {
                    live_body
                };
                (live_before, body_unreach && after_unreach)
            }

            Kind::If { cond, then, otherwise } => {
                let (live_then, then_unreach) = self.process_node(then, live_after, after_unreach);
                let (live_else, else_unreach) = match otherwise {
                    Some(els) => self.process_node(els, live_after, after_unreach),
                    None => (live_after.clone(), after_unreach),
                };

                let live_branches = match (then_unreach, else_unreach) {
                    (false, false) => {
                        self.prepend_drops(then, &live_else.diff(&live_then), at);
                        let drop_in_else = live_then.diff(&live_else);
                        match otherwise {
                            Some(els) => self.prepend_drops(els, &drop_in_else, at),
                            None if drop_in_else.is_empty() => {}
                            None => {
                                let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
                                self.emit_drops(&drop_in_else, at, &mut stmts);
                                let stmts = self.push_items(&stmts);
                                let dropped = self.push_node(Kind::Block { stmts, value: None }, self.unit(), at);
                                self.body.nodes[id.0 as usize].kind = Kind::If { cond, then, otherwise: Some(dropped) };
                            }
                        }
                        live_then.union(&live_else)
                    }
                    (true, false) => live_else,
                    (false, true) => live_then,
                    (true, true) => TargetSet::empty(self.n),
                };

                let (live_before, dying_after_cond, _) = self.value(cond, &live_branches, None, false);
                if !dying_after_cond.is_empty() {
                    // Evaluate the condition into a temp, drop values whose last use it was, then branch.
                    let unit = self.unit();
                    let cty = self.body.node(cond).ty;
                    let tmp = self.hidden_temp(at, cty);
                    let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
                    stmts.push(self.push_node(Kind::Let { local: tmp, value: cond }, unit, at));
                    self.emit_drops(&dying_after_cond, at, &mut stmts);
                    let cond_read = self.push_node(Kind::Local(tmp), cty, at);
                    if let Kind::If { cond, .. } = &mut self.body.nodes[id.0 as usize].kind {
                        *cond = cond_read;
                    }
                    let branch = self.body.move_node(id);
                    let value = if ty != unit && ty != self.s.types.never() {
                        Some(branch)
                    } else {
                        stmts.push(branch);
                        None
                    };
                    self.block(id, &stmts, value, ty, at);
                }
                (live_before, then_unreach && else_unreach)
            }

            Kind::While { id: loop_id, cond, body, .. } => {
                let mut loop_uses = TargetSet::empty(self.n);
                let mut dummy_moves = TargetSet::empty(self.n);
                if let Some(c) = cond {
                    self.collect_uses_and_moves(c, &mut loop_uses, &mut dummy_moves);
                }
                let mut body_uses = TargetSet::empty(self.n);
                self.collect_uses_and_moves(body, &mut body_uses, &mut dummy_moves);
                loop_uses.union_with(&body_uses);
                self.remove_declared_in(loop_id, &mut loop_uses);

                let dying_after_loop = loop_uses.diff(live_after);
                let header_live = live_after.union(&loop_uses);
                // what the condition binds (`while next() is .some(v)`) is read by the body, not yet dead after it
                let cond_live = header_live.union(&body_uses);

                self.exiting(loop_id, &header_live, &header_live, |this| {
                    this.process_node(body, &header_live, false);
                    match cond {
                        Some(c) if this.is_control_flow(c) => {
                            this.process_node(c, &cond_live, false);
                        }
                        Some(c) => this.nested(c, &cond_live),
                        None => {}
                    }
                });
                self.append_drops(id, &dying_after_loop, at);
                (header_live, false)
            }

            Kind::Counted { id: loop_id, var, start, end, body, .. } => {
                let mut loop_uses = TargetSet::empty(self.n);
                let mut dummy_moves = TargetSet::empty(self.n);
                self.collect_uses_and_moves(body, &mut loop_uses, &mut dummy_moves);
                if let Some(idx) = self.local_idx(var) {
                    loop_uses.remove(idx);
                }
                self.remove_declared_in(loop_id, &mut loop_uses);

                let mut bound_uses = TargetSet::empty(self.n);
                let mut bound_moves = TargetSet::empty(self.n);
                self.collect_uses_and_moves(start, &mut bound_uses, &mut bound_moves);
                self.collect_uses_and_moves(end, &mut bound_uses, &mut bound_moves);

                let dying_after_loop = loop_uses.diff(live_after);
                let header_live = live_after.union(&loop_uses);
                let mut dying_after_bounds = bound_uses.clone();
                dying_after_bounds.diff_with(&header_live);
                dying_after_bounds.diff_with(&bound_moves);

                self.exiting(loop_id, &header_live, &header_live, |this| this.process_node(body, &header_live, false));

                let keep_bounds = header_live.union(&bound_uses);
                for bound in [start, end] {
                    self.value(bound, &keep_bounds, None, false);
                }
                // Bounds use a droppable value that isn't needed inside or after the loop: evaluate them first, and drop
                // the dead value before entering the loop.
                let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::new();
                if !dying_after_bounds.is_empty() {
                    let unit = self.unit();
                    let reads = [start, end].map(|bound| {
                        let bty = self.body.node(bound).ty;
                        let tmp = self.hidden_temp(at, bty);
                        stmts.push(self.push_node(Kind::Let { local: tmp, value: bound }, unit, at));
                        self.push_node(Kind::Local(tmp), bty, at)
                    });
                    self.emit_drops(&dying_after_bounds, at, &mut stmts);
                    if let Kind::Counted { start, end, .. } = &mut self.body.nodes[id.0 as usize].kind {
                        [*start, *end] = reads;
                    }
                }
                self.append_drops(id, &dying_after_loop, at);
                if !stmts.is_empty() {
                    let looped = self.body.move_node(id);
                    let value = if ty != self.unit() && ty != self.s.types.never() {
                        Some(looped)
                    } else {
                        stmts.push(looped);
                        None
                    };
                    self.block(id, &stmts, value, ty, at);
                }
                (keep_bounds, false)
            }

            Kind::Parallel(pl) => {
                let mut loop_uses = TargetSet::empty(self.n);
                let mut dummy_moves = TargetSet::empty(self.n);
                self.collect_uses_and_moves(pl.body, &mut loop_uses, &mut dummy_moves);
                for &bl in pl.body_locals.iter() {
                    if let Some(idx) = self.local_idx(bl) {
                        loop_uses.remove(idx);
                    }
                }
                let dying_after_loop = loop_uses.diff(live_after);
                let header_live = live_after.union(&loop_uses);
                self.process_node(pl.body, &header_live, false);
                self.append_drops(id, &dying_after_loop, at);
                (header_live, false)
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
                    let flat = !self.is_control_flow(v);
                    let (before, mut dying, _) = self.value(v, &live, None, after_unreach);
                    live = before;
                    if flat && (!dying.is_empty() || !pinned_dying.is_empty()) {
                        dying.union_with(&pinned_dying);
                        new_value = self.hold(v, at, &mut trailing_after);
                        self.emit_drops(&dying, at, &mut trailing_after);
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

                            let cf = self.is_control_flow(rhs);
                            let bound = self.local_idx(local);
                            let (mut before, rhs_dying, unreach) = self.value(rhs, &live, bound, block_unreach);
                            if let Some(idx) = bound.filter(|_| cf) {
                                before.remove(idx);
                            }
                            dying.union_with(&rhs_dying);
                            stmts_changed |= self.drops_after(&dying, s_at, &mut rev_stmts);
                            rev_stmts.push(s);
                            live = before;
                            block_unreach = unreach;
                        }

                        // a whole value that is to be dropped is given another
                        Kind::Assign { place, value: rhs } if self.reassigned(place).is_some() => {
                            let Some((target, idx)) = self.reassigned(place) else { continue };
                            stmts_changed = true;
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
                            let (rhs_live, other_dying, _) = self.value(rhs, &after_rhs_live, None, false);

                            let unit = self.unit();
                            let vty = self.body.node(rhs).ty;
                            let tmp = self.hidden_temp(s_at, vty);
                            let mut seq: SmallVec<[CoreId; 8]> = SmallVec::new();
                            seq.push(self.push_node(Kind::Let { local: tmp, value: rhs }, unit, s_at));
                            seq.push(self.push_node(Kind::Drop { target, ty: place.ty }, unit, s_at));
                            let read = self.push_node(Kind::Local(tmp), vty, s_at);
                            seq.push(self.push_node(Kind::Assign { place, value: read }, unit, s_at));
                            self.emit_drops(&other_dying, s_at, &mut seq);
                            seq.extend(post_drops);

                            rev_stmts.extend(seq.into_iter().rev());
                            live = rhs_live;
                        }

                        _ if self.is_control_flow(s) => {
                            (live, block_unreach) = self.process_node(s, &live, block_unreach);
                            rev_stmts.push(s);
                        }

                        _ => {
                            let (dying, before) = self.flat(s, &live, None);
                            live = before;
                            stmts_changed |= self.drops_after(&dying, s_at, &mut rev_stmts);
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
                (live, block_unreach)
            }

            _ => {
                // Flat expression at top of a region (e.g. single-expression `if` arm).
                let (dying, keep) = self.flat(id, live_after, None);
                self.append_drops(id, &dying, at);
                (keep, false)
            }
        }
    }
}
