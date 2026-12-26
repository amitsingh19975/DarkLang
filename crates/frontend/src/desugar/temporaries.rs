//! Temporaries: a new value that is only borrowed where it is made (`mk() == x`, `peek(Box.new(1))`) has no name, so
//! the drop pass would never free it. This gives every such value an owned local, which that pass then frees like any
//! other: after its last use, and the last use of whatever borrows from it.
//!
//! One walk over the core (macros are expanded in it, and moves are explicit) with two questions, each answered by an
//! exhaustive `match` on [`Kind`], so that a new node can't be left out:
//!
//! - does an operand **borrow** its value or **take** it ([`Temporaries::walk`]);
//! - is a value **new**, owned by nothing yet ([`Temporaries::is_new`]).
//!
//! A new value that is borrowed is put in a local, bound just before the statement (or branch arm, or loop condition)
//! that reads it: it outlives the whole statement, and is only made where that statement runs. What that statement
//! calls before making it is bound first, so everything still runs in the order written. A binding only forwards: what
//! reads it borrows or takes the value as before, and a place is never bound, which would copy it. Where either answer is
//! not known, nothing is done: leaving a value is a leak, freeing one that something else owns is far worse.

use dark_lang_adt::map::FastSet;
use smallvec::SmallVec;

use super::core::{Arg, AssertLabel, Body, ClosureBody, CoreId, CoreRange, DropTarget, DynSource, Kind, Local, LocalId, LoopId, Node, Place, Root};
use super::drops::{DropFacts, owns_nothing};
use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::types::header::{Header, Mode};
use crate::types::ty::Type;
use crate::units::Stages;

/// What the node reading a value does with it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    /// Reads it: whoever owns it still does.
    Borrow,
    /// Keeps it, or passes it on to what does.
    Take,
}

struct Temporaries<'a> {
    s: &'a Session,
    stages: &'a Stages,
    body: &'a mut Body,
    owned: &'a mut Vec<(DropTarget, TypeId)>,
    facts: &'a mut DropFacts,
    owned_locals: FastSet<LocalId>,
    /// Locals that took another's value ([`DropFacts::moved`]).
    moved_into: FastSet<LocalId>,
    /// The ones whose value the source is never read for again.
    taken_over: FastSet<LocalId>,
    /// Locals whose value some read takes.
    taken: FastSet<LocalId>,
    /// The loops and scopes around the node walked.
    loops: SmallVec<[LoopId; 4]>,
    /// The bindings of temporaries not yet placed before a statement.
    pending: SmallVec<[CoreId; 4]>,
    /// The operands of this statement already walked that call something, numbered in the order they run: they must
    /// still run before a temporary made after them.
    before: SmallVec<[(u32, CoreId); 4]>,
    /// The calls walked so far.
    calls: u32,
    /// Every `let`, with the loops around it.
    lets: Vec<(LocalId, CoreId, SmallVec<[LoopId; 4]>)>,
}

/// The core as built so far, asked about its values.
pub(super) struct Values<'a> {
    pub(super) s: &'a Session,
    pub(super) nodes: &'a [Node],
    pub(super) items: &'a [CoreId],
    pub(super) closures: &'a [ClosureBody],
    /// Whether a local is already to be dropped.
    pub(super) owned: &'a dyn Fn(LocalId) -> bool,
    /// Whether a local took another's value.
    pub(super) moved_into: &'a dyn Fn(LocalId) -> bool,
}

impl Values<'_> {
    /// Whether a value of `ty` has something to drop, and is dropped by itself (one dropped by hand is the checker's).
    fn droppable(&self, stages: &Stages, ty: TypeId) -> bool {
        if !self.s.types.has_param(ty) {
            match self.s.types.get(ty) {
                Type::Int { .. }
                | Type::Index { .. }
                | Type::Float { .. }
                | Type::Within { .. }
                | Type::Mask { .. }
                | Type::Ptr { .. }
                | Type::MemRef { .. }
                | Type::Fn { thin: true, .. }
                | Type::Fn { contextless: true, .. }
                | Type::Unit
                | Type::Never
                | Type::Error
                | Type::Type
                | Type::Deferred => return false,
                Type::Nominal { entity, .. } => {
                    let wk = &self.s.well_known;
                    let view = [wk.ptr, wk.slice, wk.default_string, wk.default_bool, wk.key_path, wk.field_path, wk.case_path];
                    if view.contains(&Some(*entity)) {
                        return false;
                    }
                    let spliced = matches!(self.s.entities.header(*entity), Some(Header::Record(h)) if !h.splices.is_empty());
                    if !spliced && crate::types::header::is_copy(self.s, ty) {
                        return false;
                    }
                }
                Type::Tuple { .. } | Type::Array { .. } => {
                    if crate::types::header::is_copy(self.s, ty) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        !matches!(crate::types::layout::explicit_drop_info_of_ty(self.s, stages, ty), Ok(Some(_)))
    }

    /// Whether the value of `id` is owned by nothing yet: whoever doesn't keep it has to free it.
    pub(super) fn is_new(&self, stages: &Stages, id: CoreId) -> bool {
        let node = &self.nodes[id.0 as usize];
        // every part of a new aggregate is its own: one copied out of a borrowed value is still that value's
        let part = |v: CoreId| !self.droppable(stages, self.nodes[v.0 as usize].ty) || self.is_new(stages, v);
        let parts = |items: CoreRange| self.items[items.as_usize_range()].iter().all(|&v| part(v));
        let never = |v: CoreId| self.nodes[v.0 as usize].ty == self.s.types.never();
        match &node.kind {
            Kind::Call { f, .. } => self.gives_a_value(*f),
            Kind::IndirectCall { .. } | Kind::CallClosure { .. } => true,
            Kind::Struct(items) | Kind::Tuple(items) | Kind::Array(items) | Kind::Variant { payload: items, .. } => {
                parts(*items)
            }
            Kind::Union { value, .. } => part(*value),
            Kind::MakeClosure { closure, .. } => {
                self.closures[*closure as usize].owned
                    && !owns_nothing(self.s, self.nodes, self.closures, id)
            }
            Kind::MakeDyn { owned: true, .. } => true,
            Kind::Block { stmts, value: Some(v) } => match self.nodes[v.0 as usize].kind {
                // the value was moved out of where it was, or is a local of the block's own that nothing frees
                Kind::Local(l) => {
                    !(self.owned)(l)
                        && ((self.moved_into)(l)
                            || self.items[stmts.as_usize_range()].iter().any(|&stmt| {
                                matches!(self.nodes[stmt.0 as usize].kind,
                                    Kind::Let { local, value } if local == l && self.is_new(stages, value))
                            }))
                }
                _ => self.is_new(stages, *v),
            },
            Kind::If { then, otherwise: Some(e), .. } => {
                (never(*then) || self.is_new(stages, *then)) && (never(*e) || self.is_new(stages, *e))
            }
            // a `match`'s, a `??`'s value is what its `break`s give
            Kind::Scope { id, .. } => {
                let mut gives = self.nodes.iter().filter_map(|node| match node.kind {
                    Kind::Break { to, value: Some(v) } if to == *id => Some(v),
                    _ => None,
                });
                // (a payload moved out of the subject into a local that nothing frees is one too)
                let taken_out = |v: CoreId| {
                    matches!(self.nodes[v.0 as usize].kind, Kind::Local(l) if !(self.owned)(l) && (self.moved_into)(l))
                };
                gives.clone().next().is_some() && gives.all(|v| never(v) || taken_out(v) || self.is_new(stages, v))
            }
            Kind::Block { value: None, .. }
            | Kind::If { otherwise: None, .. }
            // a method may give a place in its receiver, which the slot alone doesn't say
            | Kind::DynCall { .. }
            | Kind::MakeDyn { owned: false, .. }
            // places: they have an owner
            | Kind::Local(_)
            | Kind::Param(_)
            | Kind::Global(_)
            | Kind::Deref(_)
            | Kind::Field { .. }
            | Kind::Element { .. }
            | Kind::ArrayElem { .. }
            | Kind::ArrayIndex { .. }
            | Kind::Payload { .. }
            | Kind::DynField { .. }
            | Kind::KeyPathGet { .. }
            // views and addresses
            | Kind::AddrOf(_)
            | Kind::SliceFromArray { .. }
            | Kind::VariadicSliceConcat { .. }
            | Kind::DynUpcast { .. }
            // constants and plain values
            | Kind::Unit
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
            | Kind::Is { .. }
            | Kind::Compare { .. }
            | Kind::GenOp { .. }
            | Kind::Not(_)
            | Kind::KeyPathOffset(_)
            | Kind::KeyPathInfo(_)
            | Kind::OutlinedLoop(_)
            | Kind::WitnessVTable { .. }
            | Kind::WitnessMethod { .. }
            | Kind::WitnessFieldOffset { .. }
            | Kind::WitnessLayout { .. }
            | Kind::VTableMeta { .. }
            | Kind::MemberDropThunk { .. }
            | Kind::DropFn { .. }
            | Kind::Ir { .. }
            | Kind::IntAssume(_)
            | Kind::IntBase(_)
            | Kind::IntHolds { .. }
            | Kind::TypeInfoField { .. }
            | Kind::TypeInfo { .. }
            // statements
            | Kind::Let { .. }
            | Kind::Assign { .. }
            | Kind::KeyPathSet { .. }
            | Kind::While { .. }
            | Kind::Counted { .. }
            | Kind::Parallel(_)
            | Kind::Break { .. }
            | Kind::Continue(_)
            | Kind::Lifting { .. }
            | Kind::Assert { .. }
            | Kind::Panic { .. }
            | Kind::Drop { .. }
            | Kind::IfAlive { .. }
            | Kind::MarkMoved(_)
            | Kind::Return(_)
            | Kind::Yield(_)
            | Kind::Unreachable => false,
        }
    }

    /// Whether `f` gives a value of its own, and not a place in what it borrowed. An `@unsafe` one may give a copy of a
    /// value that something still owns (`p.read()`), so its result is never taken to be new.
    fn gives_a_value(&self, f: EntityId) -> bool {
        matches!(self.s.entities.header(f), Some(Header::Function(h))
            if !h.is_unsafe && h.result_mode_binder.is_none() && !matches!(h.result_mode, Mode::In | Mode::Inout))
    }
}

/// Gives every new value that is only borrowed an owner: what the drop pass is then to drop. Run once on a body.
pub(super) fn own_temporaries(
    s: &Session,
    stages: &Stages,
    body: &mut Body,
    owned: &[(DropTarget, TypeId)],
    facts: &DropFacts,
) -> (Vec<(DropTarget, TypeId)>, DropFacts) {
    let (mut owned, mut facts) = (owned.to_vec(), facts.clone());
    let owned_locals = owned
        .iter()
        .filter_map(|&(target, _)| match target {
            DropTarget::Local(l) => Some(l),
            DropTarget::Param(_) => None,
        })
        .collect();
    let moved_into = facts.moved.iter().map(|&(l, _)| l).collect();
    // what is read again after it was moved out is still its owner's to the program: what took it must not free it
    let read_again = super::moves::read_after_move(s, body);
    let taken_over = facts.moved.iter().filter(|(_, from)| !read_again.contains(from)).map(|&(l, _)| l).collect();
    let root = body.root;
    let mut pass = Temporaries {
        s,
        stages,
        body,
        owned: &mut owned,
        facts: &mut facts,
        owned_locals,
        moved_into,
        taken_over,
        taken: FastSet::default(),
        loops: SmallVec::new(),
        pending: SmallVec::new(),
        before: SmallVec::new(),
        calls: 0,
        lets: Vec::new(),
    };
    pass.scoped(root, |this| this.walk(root, Use::Take));
    pass.own_borrowed_lets();
    (owned, facts)
}

impl Temporaries<'_> {
    fn droppable(&self, ty: TypeId) -> bool {
        self.values(&|_| false, &|_| false).droppable(self.stages, ty)
    }

    fn is_new(&self, id: CoreId) -> bool {
        let owned = |l| self.owned_locals.contains(&l);
        let moved = |l| self.taken_over.contains(&l);
        self.values(&owned, &moved).is_new(self.stages, id)
    }

    fn values<'v>(&'v self, owned: &'v dyn Fn(LocalId) -> bool, moved: &'v dyn Fn(LocalId) -> bool) -> Values<'v> {
        Values {
            s: self.s,
            nodes: &self.body.nodes,
            items: &self.body.items,
            closures: &self.body.closures,
            owned,
            moved_into: moved,
        }
    }

    /// How `f` takes its argument `i`.
    fn takes(&self, f: EntityId, i: usize) -> Use {
        match self.s.entities.header(f) {
            Some(Header::Function(h)) => match h.params.get(i) {
                Some(p) if p.mode_binder.is_none() && matches!(p.mode, Mode::Default | Mode::In) => Use::Borrow,
                _ => Use::Take,
            },
            _ => Use::Take,
        }
    }

    /// The operand `id`, used as `how` says.
    fn operand(&mut self, id: CoreId, how: Use) {
        let (mark, calls) = (self.calls, self.calls);
        self.walk(id, how);
        let ty = self.body.node(id).ty;
        let kept = how == Use::Borrow && self.droppable(ty) && self.is_new(id);
        // a value that is new on some paths and a place on others has one owner, which knows whether it owns
        let mixed = !kept && how == Use::Borrow && self.droppable(ty) && self.is_mixed(id);
        let kept = kept || mixed;
        if kept || self.calls != calls {
            // what ran inside `id` goes where `id` does
            self.before.retain(|&mut (at, _)| at <= mark);
        }
        if kept {
            self.run_before();
            if mixed {
                self.keep_mixed(id, ty);
            } else {
                self.keep(id, ty);
            }
        } else if self.calls != calls {
            self.before.push((self.calls, id));
        }
    }

    /// The values the branches of `id` give.
    fn leaves(&self, id: CoreId, out: &mut SmallVec<[CoreId; 4]>) {
        match self.body.node(id).kind {
            Kind::If { then, otherwise: Some(e), .. } => {
                self.leaves(then, out);
                self.leaves(e, out);
            }
            Kind::Block { value: Some(v), .. } if !self.is_new(id) => self.leaves(v, out),
            _ => out.push(id),
        }
    }

    fn is_mixed(&self, id: CoreId) -> bool {
        let mut leaves = SmallVec::new();
        self.leaves(id, &mut leaves);
        leaves.len() > 1 && leaves.iter().any(|&v| self.is_new(v))
    }

    /// `keep` for a value only some paths make: they say so, and the owner is disarmed on the others.
    fn keep_mixed(&mut self, id: CoreId, ty: TypeId) {
        let Some(bool_ty) = self.s.well_known.default_bool.and_then(|e| match self.s.entities.header(e) {
            Some(Header::Constant(crate::comptime::value::CtValue::Type(t))) => Some(*t),
            _ => None,
        }) else {
            return;
        };
        let (at, unit) = (self.body.node(id).at, self.s.types.unit());
        let owns = LocalId(self.body.locals.len() as u32);
        self.body.locals.push(Local { ty: bool_ty, assigned: true, at, name: None });
        let no = self.push(Node { kind: Kind::Bool(false), ty: bool_ty, at });
        let declared = self.push(Node { kind: Kind::Let { local: owns, value: no }, ty: unit, at });
        self.pending.push(declared);

        let mut leaves = SmallVec::new();
        self.leaves(id, &mut leaves);
        for leaf in leaves {
            if !self.is_new(leaf) {
                continue;
            }
            let node_ty = self.body.node(leaf).ty;
            let yes = self.push(Node { kind: Kind::Bool(true), ty: bool_ty, at });
            let place = Place { root: Root::Local(owns), fields: CoreRange::EMPTY, ty: bool_ty };
            let set = self.push(Node { kind: Kind::Assign { place, value: yes }, ty: unit, at });
            let value = self.move_node(leaf);
            let stmts = self.push_items(&[set]);
            debug_assert!(node_ty == self.body.node(value).ty);
            self.body.nodes[leaf.0 as usize].kind = Kind::Block { stmts, value: Some(value) };
        }
        let holder = self.bind(id, ty);
        self.own(holder, ty, &self.loops.clone());

        let read = self.push(Node { kind: Kind::Local(owns), ty: bool_ty, at });
        let not = self.push(Node { kind: Kind::Not(read), ty: bool_ty, at });
        let disarm = self.push(Node { kind: Kind::MarkMoved(DropTarget::Local(holder)), ty: unit, at });
        let unless = self.push(Node { kind: Kind::If { cond: not, then: disarm, otherwise: None }, ty: unit, at });
        self.pending.push(unless);
    }

    /// Binds what already ran in this statement, ahead of a binding that is about to be made.
    fn run_before(&mut self) {
        for (_, id) in std::mem::take(&mut self.before) {
            let ty = self.body.node(id).ty;
            let plain = !self.droppable(ty);
            // (a value that is part of another is a place: binding it would copy it)
            if ty != self.s.types.unit() && ty != self.s.types.never() && (plain || self.is_new(id)) {
                self.bind(id, ty);
            }
        }
    }

    /// Makes `id` read an owned local bound to its value: what reads `id` needn't change.
    fn keep(&mut self, id: CoreId, ty: TypeId) {
        let local = self.bind(id, ty);
        self.own(local, ty, &self.loops.clone());
    }

    /// Makes `id` read a local bound to its value ahead of the statement.
    fn bind(&mut self, id: CoreId, ty: TypeId) -> LocalId {
        let at = self.body.node(id).at;
        let local = LocalId(self.body.locals.len() as u32);
        self.body.locals.push(Local { ty, assigned: false, at, name: None });
        let value = self.move_node(id);
        self.body.nodes[id.0 as usize].kind = Kind::Local(local);
        let made = self.push(Node { kind: Kind::Let { local, value }, ty: self.s.types.unit(), at });
        self.pending.push(made);
        local
    }

    /// Walks `id`, which runs on its own (a branch's arm, a loop's condition), binding its temporaries inside it.
    fn scoped(&mut self, id: CoreId, walk: impl FnOnce(&mut Self)) {
        let before = self.pending.len();
        let outer = std::mem::take(&mut self.before);
        walk(self);
        self.before = outer;
        if self.pending.len() == before {
            return;
        }
        let made: SmallVec<[CoreId; 5]> = self.pending.drain(before..).collect();
        let moved = self.move_node(id);
        let mut list = made;
        // a `return` is a statement, not the block's value
        let value = match self.body.node(moved).kind {
            Kind::Return(_) | Kind::Break { .. } | Kind::Continue(_) => {
                list.push(moved);
                None
            }
            _ => Some(moved),
        };
        let stmts = self.push_items(&list);
        self.body.nodes[id.0 as usize].kind = Kind::Block { stmts, value };
    }

    /// A copy of the node `id`, whose place is to be taken.
    fn move_node(&mut self, id: CoreId) -> CoreId {
        let (ty, at) = (self.body.node(id).ty, self.body.node(id).at);
        let exp = self.body.exp_loc(id);
        let kind = std::mem::replace(&mut self.body.nodes[id.0 as usize].kind, Kind::Unit);
        let moved = self.push(Node { kind, ty, at });
        if let Some(range) = exp {
            // (sorted by id, and `moved` is the newest)
            self.body.exp_locs.push((moved, range));
        }
        moved
    }

    fn push_items(&mut self, list: &[CoreId]) -> CoreRange {
        let start = self.body.items.len() as u32;
        self.body.items.extend_from_slice(list);
        CoreRange { start, len: list.len() as u32 }
    }

    fn push(&mut self, node: Node) -> CoreId {
        self.body.nodes.push(node);
        CoreId(self.body.nodes.len() as u32 - 1)
    }

    /// Registers `local`, declared inside `loops`, to be dropped.
    fn own(&mut self, local: LocalId, ty: TypeId, loops: &[LoopId]) {
        let at = self.owned.len() as u32;
        self.owned.push((DropTarget::Local(local), ty));
        self.owned_locals.insert(local);
        for &id in loops {
            self.facts.in_loop.push((id, at, at + 1));
        }
    }

    /// Owns the local `stmt` binds, if the lowering made that local for a new value that nothing takes out of it.
    fn lend(&mut self, stmt: CoreId) -> bool {
        let Kind::Let { local, value } = self.body.node(stmt).kind else { return false };
        let loops = self.loops.clone();
        self.own_borrowed(local, value, &loops)
    }

    fn own_borrowed(&mut self, local: LocalId, value: CoreId, loops: &[LoopId]) -> bool {
        let Local { ty, name, .. } = self.body.locals[local.0 as usize];
        let lent = name.is_none()
            && !self.owned_locals.contains(&local)
            && !self.moved_into.contains(&local)
            && !self.taken.contains(&local)
            && self.droppable(ty)
            && self.is_new(value);
        if lent {
            self.own(local, ty, loops);
        }
        lent
    }

    /// A local the lowering made itself (a `match`'s subject, a view's source) that is bound to a new value nothing ever
    /// takes out of it: it owns that value.
    fn own_borrowed_lets(&mut self) {
        for (local, value, loops) in std::mem::take(&mut self.lets) {
            self.own_borrowed(local, value, &loops);
        }
    }

    /// The place read by `id` (a projection's base): what is read out of it is `how` it is used.
    fn base(&mut self, id: CoreId, whole: TypeId, how: Use) {
        // taking a part that is dropped out of a new value leaves the rest with no owner: the value is left as it is
        let how = if how == Use::Take && self.droppable(whole) { Use::Take } else { Use::Borrow };
        self.operand(id, how);
    }

    fn items(&mut self, range: CoreRange, how: Use) {
        for i in range.as_usize_range() {
            let v = self.body.items[i];
            self.operand(v, how);
        }
    }

    fn args(&mut self, range: CoreRange, how: impl Fn(&Self, usize) -> Use) {
        for (i, at) in range.as_usize_range().enumerate() {
            match self.body.args[at] {
                Arg::Value(v) => {
                    let how = how(self, i);
                    self.operand(v, how);
                }
                Arg::Place(p) => self.place(p.root),
                Arg::Type(_)
                | Arg::KnownType(_)
                | Arg::Const { .. }
                | Arg::DefaultConst(_)
                | Arg::ModeBind { .. }
                | Arg::ModeForward { .. } => {}
            }
        }
    }

    fn place(&mut self, root: Root) {
        match root {
            Root::Expr(e) => {
                let ran = self.before.len();
                self.operand(e, Use::Borrow);
                // (a place: it is not to be bound as a value)
                self.before.truncate(ran);
            }
            Root::Local(_) | Root::Param(_) | Root::Global(_) => {}
        }
    }

    fn in_loop(&mut self, id: LoopId, walk: impl FnOnce(&mut Self)) {
        self.loops.push(id);
        walk(self);
        self.loops.pop();
    }

    /// Walks the operands of `id`, whose own value is used as `how` says.
    fn walk(&mut self, id: CoreId, how: Use) {
        let ty = self.body.node(id).ty;
        let kind = self.body.node(id).kind.clone();
        if matches!(
            kind,
            Kind::Call { .. }
                | Kind::IndirectCall { .. }
                | Kind::DynCall { .. }
                | Kind::CallClosure { .. }
                | Kind::OutlinedLoop(_)
                | Kind::Ir { .. }
        ) {
            self.calls += 1;
        }
        match kind {
            Kind::Local(l) => {
                if how == Use::Take && self.droppable(ty) {
                    self.taken.insert(l);
                }
            }
            Kind::Call { f, args } => self.args(args, |this, i| this.takes(f, i)),
            // the modes of a function value's and a method's parameters are not kept here
            Kind::IndirectCall { callee, args } => {
                self.operand(callee, Use::Borrow);
                self.args(args, |_, _| Use::Take);
            }
            Kind::DynCall { receiver, args, .. } => {
                self.walk(receiver, Use::Take);
                self.args(args, |_, _| Use::Take);
            }
            Kind::CallClosure { closure, args } => {
                self.args(args, |this, i| match this.body.closures[closure as usize].param_modes.get(i) {
                    Some(Mode::Default | Mode::In) => Use::Borrow,
                    _ => Use::Take,
                });
            }
            Kind::MakeClosure { captures, .. } => self.args(captures, |_, _| Use::Take),
            // (its operands are in `items`, not `args`)
            Kind::CtBuiltin { args, .. } => self.items(args, Use::Borrow),
            Kind::Struct(items) | Kind::Tuple(items) | Kind::Array(items) | Kind::Variant { payload: items, .. } => {
                self.items(items, Use::Take)
            }
            Kind::VariadicSliceConcat { parts, .. } => self.items(parts, Use::Borrow),
            Kind::Union { value, .. } => self.operand(value, Use::Take),
            Kind::SliceFromArray { array, .. } => {
                if let Some(a) = array {
                    self.operand(a, Use::Borrow);
                }
            }
            Kind::Field { base, .. }
            | Kind::Element { base, .. }
            | Kind::ArrayElem { base, .. }
            | Kind::Payload { value: base, .. }
            | Kind::DynField { receiver: base, .. } => self.base(base, ty, how),
            Kind::ArrayIndex { base, index } => {
                self.operand(index, Use::Borrow);
                self.base(base, ty, how);
            }
            Kind::KeyPathGet { base, kp } => {
                self.operand(kp, Use::Borrow);
                self.base(base, ty, how);
            }
            Kind::KeyPathSet { place, kp, value } => {
                self.place(place.root);
                self.operand(kp, Use::Borrow);
                self.operand(value, Use::Take);
            }
            Kind::Deref(v)
            | Kind::AddrOf(v)
            | Kind::Is { value: v, .. }
            | Kind::Not(v)
            | Kind::IntAssume(v)
            | Kind::IntBase(v)
            | Kind::IntHolds { val: v, .. }
            | Kind::VTableMeta { vtable: v, .. }
            | Kind::DynUpcast { source: v, .. } => self.operand(v, Use::Borrow),
            Kind::TypeCmp { lhs: a, rhs: b, .. } | Kind::Compare { a, b, .. } | Kind::GenOp { lhs: a, rhs: b, .. } => {
                self.operand(a, Use::Borrow);
                self.operand(b, Use::Borrow);
            }
            Kind::TypeInfoField { ty_expr, .. } => {
                if let Some(e) = ty_expr {
                    self.operand(e, Use::Borrow);
                }
            }
            Kind::MakeDyn { source, owned, .. } => match source {
                DynSource::Place(p) => self.place(p.root),
                DynSource::Value(v) => self.operand(v, if owned { Use::Take } else { Use::Borrow }),
            },
            Kind::Ir { values, .. } => {
                for &(_, v) in values.iter() {
                    self.operand(v, Use::Take);
                }
            }
            // a block's and a branch's value is used as theirs is; a new one is kept where it is borrowed, outside them
            Kind::Block { stmts, value } => {
                let outer = std::mem::take(&mut self.pending);
                let mut list: SmallVec<[CoreId; 8]> = SmallVec::new();
                // where each statement ends in `list`, after the temporaries bound for it
                let mut ends: SmallVec<[usize; 8]> = SmallVec::new();
                for i in stmts.as_usize_range() {
                    let stmt = self.body.items[i];
                    let earlier = std::mem::take(&mut self.before);
                    self.walk(stmt, Use::Take);
                    self.before = earlier;
                    list.extend(self.pending.drain(..));
                    list.push(stmt);
                    ends.push(list.len());
                }
                self.pending = outer;
                if let Some(v) = value {
                    self.scoped(v, |this| this.walk(v, how));
                }
                // a block that binds a new value to read something out of it (a `String` given as a `str`): what it gives
                // may borrow that local, so the local is bound beside the statement that reads the block. Asked after the
                // value is walked: a local it moves out (a collection literal's) is not one.
                let mut leading = 0;
                for &end in ends.iter().take_while(|_| value.is_some()) {
                    if !self.lend(list[end - 1]) {
                        break;
                    }
                    leading = end;
                }
                if leading > 0 {
                    self.run_before();
                    self.pending.extend(list.drain(..leading));
                }
                if leading > 0 || list.len() != stmts.len as usize {
                    let stmts = self.push_items(&list);
                    self.body.nodes[id.0 as usize].kind = Kind::Block { stmts, value };
                }
            }
            Kind::If { cond, then, otherwise } => {
                self.operand(cond, Use::Borrow);
                for arm in std::iter::once(then).chain(otherwise) {
                    self.scoped(arm, |this| this.walk(arm, how));
                }
            }
            Kind::Scope { id, body } => self.in_loop(id, |this| this.scoped(body, |this| this.walk(body, how))),
            Kind::Let { local, value } => {
                self.lets.push((local, value, self.loops.clone()));
                // a part of a value bound by the lowering to be read (`boxed().s` given as a `str`) is not taken out
                let part = matches!(
                    self.body.node(value).kind,
                    Kind::Field { .. } | Kind::Element { .. } | Kind::ArrayElem { .. }
                );
                // one that is only sometimes new is read too, unless it is moved on from there
                let given = self.facts.moved.iter().any(|&(_, from)| from == DropTarget::Local(local));
                let read = (part || (!given && self.droppable(self.body.node(value).ty) && self.is_mixed(value)))
                    && self.body.local(local).name.is_none()
                    && !self.owned_locals.contains(&local)
                    && !self.moved_into.contains(&local);
                self.operand(value, if read { Use::Borrow } else { Use::Take });
            }
            Kind::Assign { place, value } => {
                self.place(place.root);
                self.operand(value, Use::Take);
            }
            Kind::While { id, cond, body, .. } => self.in_loop(id, |this| {
                if let Some(c) = cond {
                    this.scoped(c, |this| this.operand(c, Use::Borrow));
                }
                this.scoped(body, |this| this.walk(body, Use::Take));
            }),
            Kind::Counted { id, start, end, body, .. } => {
                self.operand(start, Use::Borrow);
                self.operand(end, Use::Borrow);
                self.in_loop(id, |this| this.scoped(body, |this| this.walk(body, Use::Take)));
            }
            Kind::Parallel(p) => {
                for axis in p.axes.iter() {
                    self.operand(axis.start, Use::Borrow);
                    self.operand(axis.end, Use::Borrow);
                }
                self.scoped(p.body, |this| this.walk(p.body, Use::Take));
            }
            Kind::Break { value, .. } => {
                if let Some(v) = value {
                    self.operand(v, Use::Take);
                }
            }
            // inside the `return`: a body that is one expression stays a `return`
            Kind::Return(value) => {
                if let Some(v) = value {
                    self.scoped(v, |this| this.operand(v, Use::Take));
                }
            }
            Kind::Yield(value) => {
                if let Some(v) = value {
                    self.operand(v, Use::Take);
                }
            }
            Kind::IfAlive { body, .. } => self.scoped(body, |this| this.walk(body, Use::Take)),
            Kind::Assert { cond, msg, labels, .. } => {
                self.operand(cond, Use::Borrow);
                if let Some(m) = msg {
                    self.operand(m, Use::Borrow);
                }
                for label in labels.iter() {
                    if let AssertLabel::Value { val, .. } = label {
                        // (read only where the assert fails)
                        self.scoped(*val, |this| this.operand(*val, Use::Borrow));
                    }
                }
            }
            Kind::Panic { msg } => {
                if let Some(m) = msg {
                    self.operand(m, Use::Borrow);
                }
            }
            // no operands (an outlined loop's are all compile-time or places)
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
            | Kind::Param(_)
            | Kind::Global(_)
            | Kind::KeyPathOffset(_)
            | Kind::KeyPathInfo(_)
            | Kind::OutlinedLoop(_)
            | Kind::WitnessVTable { .. }
            | Kind::WitnessMethod { .. }
            | Kind::WitnessFieldOffset { .. }
            | Kind::WitnessLayout { .. }
            | Kind::MemberDropThunk { .. }
            | Kind::DropFn { .. }
            | Kind::TypeInfo { .. }
            | Kind::Continue(_)
            | Kind::Lifting { .. }
            | Kind::Drop { .. }
            | Kind::MarkMoved(_)
            | Kind::Unreachable => {}
        }
    }
}
