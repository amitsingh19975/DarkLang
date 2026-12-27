//! What is read after it was moved, on the core: the lowering says where ownership is transferred (`MarkMoved`), so a
//! forward pass over the flow graph finds every read that can come after it.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::core::{Arg, Body, CoreId, CoreRange, DropTarget, Kind, LocalId, Place, Root};
use super::flow::{self, Event, Graph};
use super::linear::{Linear, Part};
use super::place::{Base, Path, Step};
use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::syntax::NodeId;
use super::borrow::{self, Borrower};
use crate::types::header::{Header, Mode, ResultRegionResolution};
use crate::types::layout::LinearFieldKey;

#[derive(Clone)]
struct Moved {
    why: Why,
    /// Moved on some paths only.
    maybe: bool,
    target: DropTarget,
    /// The part moved: empty for the whole value.
    path: Path,
    ty: TypeId,
    at: NodeId,
    /// Of a borrow: what `target` holds a view of.
    owner: Option<DropTarget>,
    /// Of a borrow: the part of `owner` viewed, empty for the whole of it.
    of: Path,
    /// Of a borrow: only moving `owner` ends it. A closure reads the variable itself, so it sees what it changes to.
    moves_only: bool,
}

/// A read that some path reaches after what it reads was moved.
#[derive(Clone, Copy, Debug)]
pub struct MovedRead {
    pub target: DropTarget,
    /// The type of the part moved (invalid where only reading it would say).
    pub ty: TypeId,
    /// Where only a part of the value was moved: the field it is in.
    pub field: Option<IdentifierId>,
    /// Whether the read takes in more than what was moved.
    pub whole: bool,
    pub read: NodeId,
    /// Where it was moved, or (with no value yet) declared.
    pub moved: NodeId,
    pub why: Why,
    /// Of a linear value left unconsumed: the field of it that is.
    pub linear_field: Option<LinearFieldKey>,
    /// Where that value's local is declared (a parameter's is known by its number).
    pub declared: NodeId,
    /// Of a view read after its owner went: the owner.
    pub owner: Option<DropTarget>,
    /// The owner's name, filled in by who has the body.
    pub owner_name: Option<IdentifierId>,
}

/// Why a place has no value to read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Why {
    Moved,
    /// Not a lack of value: `target` holds a view of `owner`.
    Borrows,
    /// What `target` holds is a view of a value that was moved.
    Dangling,
    /// The same, of a value that was changed: passed `inout` or assigned.
    Stale,
    /// It was never given one.
    Unset,
    /// An `out` parameter still without one where the function returns (`read` is that place).
    UnsetAtExit,
    /// A linear value still there where it goes away (`moved` is its declaration); the text says how it goes.
    Unconsumed(&'static str),
    /// A linear value consumed on one side of a branch only.
    OneBranch,
    /// A linear value consumed only inside a loop that may not run.
    SkippableLoop,
    /// Nothing is there to consume: the variant holds nothing linear. (Never reported.)
    Vacant,
}

fn target_of(base: Base) -> DropTarget {
    match base {
        Base::Local(l) => DropTarget::Local(l),
        Base::Param(p) => DropTarget::Param(p),
    }
}

/// Whether one of the two paths is inside the other: reading either reads what the other took.
fn overlap(a: &[Step], b: &[Step]) -> bool {
    a.iter().zip(b).all(|(x, y)| x == y)
}

/// What a view is of: each owner, and the part of it.
type Owners = SmallVec<[View; 2]>;

/// One owner viewed: the fields of a borrow in [`Moved`].
#[derive(Clone, PartialEq)]
struct View {
    owner: DropTarget,
    of: Path,
    moves_only: bool,
}

impl Borrower for Moves<'_> {
    type Out = Owners;

    fn body(&self) -> &Body {
        self.body
    }

    /// A view's type says so. A function value's says nothing of what it captured, so one that is read by name may.
    fn carries(&self, id: CoreId) -> bool {
        let node = self.body.node(id);
        node.ty != TypeId::INVALID
            && (crate::types::header::is_view_type(self.s, node.ty)
                || matches!(node.kind, Kind::Local(_) | Kind::Param(_) | Kind::Field { .. } | Kind::Element { .. } | Kind::Payload { .. })
                    && matches!(self.s.types.get(node.ty), crate::types::ty::Type::Fn { .. }))
    }

    /// (a part of a view is a view of the same, not of the holder)
    fn named(&self, id: CoreId, out: &mut Owners) -> bool {
        let Some((base, _)) = self.body.place_of(id) else { return false };
        self.held(target_of(base), out);
        true
    }

    fn lent(&self, arg: Arg, out: &mut Owners) {
        self.source(arg, out);
    }

    fn call(&self, id: CoreId, out: &mut Owners) {
        if !self.carries(id) {
            return;
        }
        match self.body.node(id).kind {
            Kind::Call { f, args } => self.from_regions(id, f, args, out),
            // (nothing says what such a result views: any argument, and what the function value holds)
            Kind::IndirectCall { callee, args } => {
                self.views(callee, out);
                for &arg in self.body.args(args) {
                    self.source(arg, out);
                }
            }
            Kind::CallClosure { args, .. } => {
                for &arg in self.body.args(args) {
                    self.source(arg, out);
                }
            }
            // (the receiver, as a method's result is of its `self`)
            Kind::DynCall { receiver, .. } => self.source(Arg::Value(receiver), out),
            _ => {}
        }
    }

    fn closure(&self, closure: u32, captures: CoreRange, out: &mut Owners) {
        let by_ref = self.body.closures.get(closure as usize).map(|c| &c.captures);
        for (i, &arg) in self.body.args(captures).iter().enumerate() {
            match arg {
                Arg::Value(v) => self.views(v, out),
                _ if by_ref.and_then(|c| c.get(i)).is_some_and(|c| c.by_ref) => self.captured(arg, out),
                _ => {}
            }
        }
    }

    fn exits(&self, id: super::core::LoopId) -> SmallVec<[CoreId; 4]> {
        self.body
            .nodes
            .iter()
            .filter_map(|n| match n.kind {
                Kind::Break { to, value: Some(v) } if to == id => Some(v),
                _ => None,
            })
            .collect()
    }
}

fn add(owners: &mut Owners, view: View) {
    if !owners.contains(&view) {
        owners.push(view);
    }
}

/// The parts moved on some path to here. `None`: this point is not reached.
type State = Option<SmallVec<[Moved; 4]>>;

struct Moves<'a> {
    s: &'a Session,
    body: &'a Body,
    /// What has to be consumed by hand.
    linear: &'a [Linear],
    instance: Option<&'a Instance>,
    /// The targets a deferred consumer takes where nothing else did.
    guarded: SmallVec<[DropTarget; 2]>,
    state: State,
    found: Vec<MovedRead>,
    /// Where the node walked is written.
    at: NodeId,
    /// Off while the loops are run to learn what a turn moves.
    report: bool,
}

/// The reads some path reaches after moving what they read, or a part of it: one per target and place read.
/// `unset` are the `out` parameters, which have no value on entry and must have one on every return.
/// `linear` are the targets that have to be consumed by hand. `ends` says the body can run off its end (it gives no
/// value): where one that gives a value seems to, the lowering has lost a `return`, and nothing is said there.
/// What only the check of a generic body's instance has: it has no other look at what the source throws away (so a
/// linear value left in a local of the lowering's is reported), and the parts of the body not typed until an instance
/// is made are not lowered, so each is taken to consume what its source names.
pub(super) struct Instance {
    pub named: Vec<(CoreId, DropTarget)>,
}

pub(super) fn read_after_move(
    s: &Session,
    body: &Body,
    unset: &[u16],
    linear: &[Linear],
    ends: bool,
    instance: Option<&Instance>,
) -> Vec<MovedRead> {
    let entry: SmallVec<[Moved; 4]> = unset
        .iter()
        .map(|&p| Moved { why: Why::Unset, maybe: false, target: DropTarget::Param(p), path: Path::new(), ty: TypeId::INVALID, at: body.node(body.root).at, owner: None, of: Path::new(), moves_only: false })
        .collect();
    let mut pass = Moves {
        s,
        body,
        state: None,
        found: Vec::new(),
        at: body.node(body.root).at,
        report: true,
        linear,
        instance,
        guarded: body
            .nodes
            .iter()
            .filter_map(|n| match n.kind {
                Kind::IfAlive { target, .. } => Some(target),
                _ => None,
            })
            .collect(),
    };
    let mut graph = flow::build(s, body);
    graph.push_end(Event::Return);
    // (what is left of the parameters goes where the body ends)
    if ends {
        graph.push_end(Event::LeaveParams("goes out of scope"));
    }
    pass.solve(&graph, entry);
    pass.found
}

/// The state where two paths meet: what only one of them moved is moved on some paths.
fn join(into: &mut State, other: &State) {
    let Some(other) = other else { return };
    let Some(into) = into else {
        *into = Some(other.clone());
        return;
    };
    let same = |a: &Moved, b: &Moved| {
        a.target == b.target && a.path == b.path && (a.why == Why::Borrows) == (b.why == Why::Borrows) && (a.why != Why::Borrows || (a.owner == b.owner && a.of == b.of && a.moves_only == b.moves_only))
    };
    for moved in into.iter_mut() {
        let there = other.iter().find(|m| same(m, moved));
        moved.maybe |= there.is_none_or(|m| m.maybe);
        // (a use of what one side moved is still a use of it)
        if moved.why == Why::Vacant
            && let Some(m) = there
        {
            moved.why = m.why;
            moved.at = m.at;
        }
    }
    for moved in other {
        if !into.iter().any(|m| same(m, moved)) {
            into.push(Moved { maybe: true, ..moved.clone() });
        }
    }
}

/// Whether every path moved the place (or what it is in); what never had a value has nothing to consume.
fn consumed(state: &[Moved], target: DropTarget, step: Option<Step>) -> bool {
    state.iter().any(|m| {
        if m.target != target || m.maybe || m.why == Why::Borrows {
            return false;
        }
        let rest = match (step.as_ref(), m.path.split_first()) {
            (Some(step), Some((first, rest))) if first == step => rest,
            _ => &m.path[..],
        };
        // (taking what a variant holds takes the value)
        rest.first().is_none_or(|s| matches!(s, Step::Payload(..)))
    })
}

impl Moves<'_> {
    /// Reads the part `path` of `target`; a `tag` read looks at which variant it is, not at any payload.
    fn read(&mut self, target: DropTarget, path: &[Step], tag: bool) {
        let Some(state) = &self.state else { return };
        if !self.report {
            return;
        }
        let hit = state.iter().find(|m| {
            !matches!(m.why, Why::Vacant | Why::Borrows) && m.target == target && overlap(&m.path, path) && (!tag || m.path.len() <= path.len())
        });
        let Some(hit) = hit else { return };
        if !self.found.iter().any(|f| f.target == target && f.read == self.at) {
            self.found.push(MovedRead {
                target,
                ty: hit.ty,
                field: hit.path.iter().find_map(|step| match step {
                    Step::Field(name) => Some(*name),
                    _ => None,
                }),
                whole: path.len() < hit.path.len(),
                read: self.at,
                moved: hit.at,
                why: hit.why,
                linear_field: None,
                declared: hit.at,
                owner: hit.owner,
                owner_name: None,
            });
        }
    }

    /// Notes a linear value's problem, once for each place it shows.
    fn linear_problem(&mut self, target: DropTarget, key: Option<LinearFieldKey>, ty: TypeId, read: NodeId, other: NodeId, why: Why) {
        if !self.report
            || self.found.iter().any(|f| f.target == target && f.linear_field == key && f.read == read && f.why == why)
        {
            return;
        }
        let declared = match target {
            DropTarget::Local(l) => self.body.local(l).at,
            DropTarget::Param(_) => self.body.node(self.body.root).at,
        };
        self.found.push(MovedRead { target, ty, field: None, whole: false, read, moved: other, why, linear_field: key, declared, owner: None, owner_name: None });
    }

    /// `target` goes away here: it has been consumed on every path by now.
    fn leaves(&mut self, target: DropTarget, at: Option<NodeId>, reason: &'static str) {
        let Some(linear) = self.linear.iter().find(|l| l.target == target) else { return };
        let Some(state) = &self.state else { return };
        let declared = match target {
            DropTarget::Local(l) => self.body.local(l).at,
            DropTarget::Param(_) => self.body.node(self.body.root).at,
        };
        let left: SmallVec<[_; 2]> =
            linear.parts.iter().filter(|p| !consumed(state, target, Linear::path(p.key))).copied().collect();
        for p in left {
            self.linear_problem(target, p.key, p.ty, at.unwrap_or(declared), declared, Why::Unconsumed(reason));
        }
    }

    fn leave_params(&mut self, reason: &'static str) {
        let linear = self.linear;
        for l in linear.iter().rev().filter(|l| matches!(l.target, DropTarget::Param(_))) {
            self.leaves(l.target, None, reason);
        }
    }

    /// These locals are gone, and say nothing where this path meets another (what they viewed stays: a block's value may
    /// still be it).
    fn forget(&mut self, gone: &[LocalId]) {
        if let Some(state) = &mut self.state {
            state.retain(|m| m.why == Why::Borrows || !matches!(m.target, DropTarget::Local(l) if gone.contains(&l)));
        }
    }

    /// How the value of `local` goes at the end of its scope: the lowering's own local holds what was thrown away.
    fn going(&self, local: LocalId) -> &'static str {
        if self.body.local(local).name.is_some() { "goes out of scope" } else { "is discarded" }
    }

    /// Two sides of a branch meet: a linear value is consumed on both or neither.
    fn sides(&mut self, at: NodeId, a: &State, b: &State) {
        let (Some(a), Some(b)) = (a, b) else { return };
        let linear = self.linear;
        for l in linear {
            // (a deferred consumer takes it on the path that did not)
            if self.guarded.contains(&l.target) {
                continue;
            }
            for &Part { key, ty, .. } in &l.parts {
                let step = Linear::path(key);
                if consumed(a, l.target, step) == consumed(b, l.target, step) {
                    continue;
                }
                let side = if consumed(a, l.target, step) { a } else { b };
                if let Some(m) = side.iter().find(|m| m.target == l.target && m.why == Why::Moved) {
                    let moved = m.at;
                    self.linear_problem(l.target, key, ty, at, moved, Why::OneBranch);
                }
            }
        }
    }

    /// A linear value that still is there is written over.
    fn overwrites(&mut self, target: DropTarget, path: &[Step], reason: &'static str) {
        let Some(linear) = self.linear.iter().find(|l| l.target == target) else { return };
        let Some(state) = &self.state else { return };
        let left: SmallVec<[_; 2]> = linear
            .parts
            .iter()
            .filter(|p| {
                let step = Linear::path(p.key);
                let written = path.is_empty() || (path.len() == 1 && path.first() == step.as_ref());
                written && !consumed(state, target, step)
            })
            .copied()
            .collect();
        for p in left {
            let at = self.at;
            self.linear_problem(target, p.key, p.ty, at, at, Why::Unconsumed(reason));
        }
    }

    /// The function returns here: every `out` parameter has its value by now.
    fn returns(&mut self) {
        let Some(state) = &self.state else { return };
        if !self.report {
            return;
        }
        for unset in state.iter().filter(|m| m.why == Why::Unset && matches!(m.target, DropTarget::Param(_))) {
            if !self.found.iter().any(|f| f.target == unset.target && f.why == Why::UnsetAtExit) {
                self.found.push(MovedRead {
                    target: unset.target,
                    ty: unset.ty,
                    field: None,
                    whole: false,
                    read: self.at,
                    moved: unset.at,
                    why: Why::UnsetAtExit,
                    linear_field: None,
                    declared: unset.at,
                    owner: None,
                    owner_name: None,
                });
            }
        }
    }

    fn is_copy(&self, ty: TypeId) -> bool {
        if !self.s.types.has_param(ty) {
            return crate::types::header::is_copy(self.s, ty);
        }
        crate::types::header::is_copy_with_bounds(self.s, ty, &self.body.copies)
    }

    /// `target` (or the parts of it the lets before this bound) is moved.
    fn moved(&mut self, target: DropTarget, from: &[CoreId], at: NodeId) {
        let mut paths: SmallVec<[(Path, TypeId); 2]> = SmallVec::new();
        for &value in from {
            if let Some((t, path)) = self.body.place_of(value).map(|(base, path)| (target_of(base), path))
                && t == target
            {
                paths.push((path, self.body.node(value).ty));
            }
        }
        if paths.is_empty() {
            match target {
                DropTarget::Local(l) => paths.push((Path::new(), self.body.local(l).ty)),
                // (its type is only known from what reads it)
                DropTarget::Param(_) => paths.push((Path::new(), TypeId::INVALID)),
            }
        }
        // the lowering records a move of every generic value: one the bounds make `Copy` is only copied
        paths.retain(|(_, ty)| *ty == TypeId::INVALID || !self.is_copy(*ty));
        let mut ended: SmallVec<[Path; 2]> = SmallVec::new();
        if let Some(state) = &mut self.state {
            for (path, ty) in paths {
                if !state.iter().any(|m| m.target == target && m.why != Why::Borrows && m.path == path) {
                    state.push(Moved { why: Why::Moved, maybe: false, target, path: path.clone(), ty, at, owner: None, of: Path::new(), moves_only: false });
                }
                ended.push(path);
            }
        }
        for path in ended {
            self.dangle(target, &path, Why::Dangling, at);
        }
    }

    /// What views the part `path` of `owner` has nothing to read from here on.
    fn dangle(&mut self, owner: DropTarget, path: &[Step], why: Why, at: NodeId) {
        let Some(state) = &mut self.state else { return };
        let holders: SmallVec<[DropTarget; 2]> = state
            .iter()
            .filter(|m| m.why == Why::Borrows && m.owner == Some(owner) && m.target != owner && overlap(&m.of, path) && (why == Why::Dangling || !m.moves_only))
            .map(|m| m.target)
            .collect();
        for holder in holders {
            if !state.iter().any(|m| m.target == holder && matches!(m.why, Why::Dangling | Why::Stale)) {
                state.push(Moved { why, maybe: false, target: holder, path: Path::new(), ty: TypeId::INVALID, at, owner: Some(owner), of: Path::new(), moves_only: false });
            }
        }
    }

    /// `place` was changed: views of what it covers are of what was there before.
    fn changed(&mut self, place: Place) {
        let (path, at) = (self.body.path_of(place), self.at);
        match place.root {
            Root::Local(l) => self.dangle(DropTarget::Local(l), &path, Why::Stale, at),
            Root::Param(p) => self.dangle(DropTarget::Param(p), &path, Why::Stale, at),
            Root::Global(_) | Root::Expr(_) => {}
        }
    }

    /// The places a call changes: those it is given `inout`.
    fn changes(&mut self, id: CoreId) {
        let (args, f) = match self.body.node(id).kind {
            Kind::Call { f, args } => (args, Some(f)),
            Kind::DynCall { args, .. } | Kind::IndirectCall { args, .. } => (args, None),
            _ => return,
        };
        self.at = self.body.node(id).at;
        // (a call through a value passes a place only where it may change it)
        let writes = |i: usize| match f.map(|f| self.s.entities.header(f)) {
            Some(Some(Header::Function(h))) => h.params.get(i).is_some_and(|p| p.mode == Mode::Inout),
            _ => true,
        };
        let places: SmallVec<[Place; 4]> = self
            .body
            .args(args)
            .iter()
            .enumerate()
            .filter_map(|(i, arg)| match *arg {
                Arg::Place(p) if writes(i) => Some(p),
                _ => None,
            })
            .collect();
        for place in places {
            self.changed(place);
        }
    }

    /// `holder` now holds views of `owners`.
    fn hold(&mut self, holder: DropTarget, owners: Owners) {
        let at = self.at;
        let Some(state) = &mut self.state else { return };
        for View { owner, of, moves_only } in owners {
            let same = |m: &Moved| m.why == Why::Borrows && m.target == holder && m.owner == Some(owner) && m.of == of && m.moves_only == moves_only;
            if owner != holder && !state.iter().any(same) {
                state.push(Moved { why: Why::Borrows, maybe: false, target: holder, path: Path::new(), ty: TypeId::INVALID, at, owner: Some(owner), of, moves_only });
            }
        }
    }

    /// The views `target` holds.
    fn held(&self, target: DropTarget, out: &mut Owners) {
        for m in self.state.iter().flatten().filter(|m| m.why == Why::Borrows && m.target == target) {
            if let Some(owner) = m.owner {
                add(out, View { owner, of: m.of.clone(), moves_only: m.moves_only });
            }
        }
    }

    /// What reading the part `path` of `target` hands on: the views it holds, and the part itself where it owns what a
    /// view of it would point into.
    fn lends(&self, target: DropTarget, ty: TypeId, path: Path, out: &mut Owners) {
        self.held(target, out);
        if ty != TypeId::INVALID && !self.is_copy(ty) {
            add(out, View { owner: target, of: path, moves_only: false });
        }
    }

    /// What a closure that takes `arg` by reference borrows: the variable, and what that views.
    fn captured(&self, arg: Arg, out: &mut Owners) {
        let Arg::Place(p) = arg else { return };
        let (target, ty) = match p.root {
            Root::Local(l) => (DropTarget::Local(l), self.body.local(l).ty),
            Root::Param(i) => (DropTarget::Param(i), p.ty),
            Root::Global(_) | Root::Expr(_) => return,
        };
        self.held(target, out);
        if !self.is_copy(ty) {
            add(out, View { owner: target, of: self.body.path_of(p), moves_only: true });
        }
    }

    /// What a pattern's name borrows: it is bound to a part of a value and does not own it.
    fn bound(&self, local: LocalId, value: CoreId, out: &mut Owners) {
        let (name, ty) = (self.body.local(local).name, self.body.local(local).ty);
        if name.is_none() || self.is_copy(ty) || self.body.owned.iter().any(|&(t, _)| t == DropTarget::Local(local)) {
            return;
        }
        if let Some((base, path)) = self.body.place_of(value)
            && path.iter().any(|step| matches!(step, Step::Payload(..)))
        {
            add(out, View { owner: target_of(base), of: path, moves_only: false });
        }
    }

    fn root_type(&self, target: DropTarget, place_ty: TypeId) -> TypeId {
        match target {
            DropTarget::Local(l) => self.body.local(l).ty,
            DropTarget::Param(_) => place_ty,
        }
    }

    /// What an argument a result may borrow from lends it: a view passes on what it views, an owner is what is viewed.
    fn source(&self, arg: Arg, out: &mut Owners) {
        match arg {
            Arg::Value(v) => match self.body.place_of(v) {
                Some((base, path)) => {
                    let target = target_of(base);
                    self.lends(target, self.root_type(target, self.body.node(v).ty), path, out);
                }
                // (an element of an array is a part of it, whichever it is, and so is a place a call gives: `a[0]`)
                None => match self.body.node(v).kind {
                    Kind::ArrayElem { base, .. } | Kind::ArrayIndex { base, .. } => self.source(Arg::Value(base), out),
                    Kind::Call { f, args } if self.gives_a_place(f) => self.from_regions(v, f, args, out),
                    _ => self.views(v, out),
                },
            },
            Arg::Place(p) => match p.root {
                Root::Local(l) => self.lends(DropTarget::Local(l), self.body.local(l).ty, self.body.path_of(p), out),
                Root::Param(i) => self.lends(DropTarget::Param(i), p.ty, self.body.path_of(p), out),
                Root::Global(_) | Root::Expr(_) => {}
            },
            _ => {}
        }
    }

    fn arg_type(&self, arg: Arg) -> TypeId {
        match arg {
            Arg::Value(v) => self.body.node(v).ty,
            Arg::Place(p) => match p.root {
                Root::Local(l) => self.body.local(l).ty,
                _ => p.ty,
            },
            _ => TypeId::INVALID,
        }
    }

    /// What `arg` itself views, without a borrow of it.
    fn through(&self, arg: Arg, out: &mut Owners) {
        match arg {
            Arg::Value(v) => match self.body.place_of(v) {
                Some((base, _)) => self.held(target_of(base), out),
                None => self.views(v, out),
            },
            Arg::Place(p) => match p.root {
                Root::Local(l) => self.held(DropTarget::Local(l), out),
                Root::Param(i) => self.held(DropTarget::Param(i), out),
                Root::Global(_) | Root::Expr(_) => {}
            },
            _ => {}
        }
    }

    fn gives_a_place(&self, f: EntityId) -> bool {
        matches!(self.s.entities.header(f), Some(Header::Function(h)) if matches!(h.result_mode, Mode::In | Mode::Inout))
    }

    /// Lends what the header of `f` says the result of the call `id` borrows from.
    fn from_regions(&self, id: CoreId, f: EntityId, args: CoreRange, out: &mut Owners) {
        let Some(Header::Function(h)) = self.s.entities.header(f) else { return };
        if let ResultRegionResolution::Params(from) = h.resolve_result_regions(self.s, None, Some(self.body.node(id).ty)) {
            let result = self.body.node(id).ty;
            let projected = matches!(h.result_mode, Mode::In | Mode::Inout);
            for i in from {
                if let Some(&arg) = self.body.args(args).get(i as usize) {
                    let ty = self.arg_type(arg);
                    // a view that can't point into the argument is of what the argument views
                    if !projected && ty != TypeId::INVALID && result != TypeId::INVALID && !crate::types::header::may_view_into(self.s, result, ty) {
                        self.through(arg, out);
                    } else {
                        self.source(arg, out);
                    }
                }
            }
        }
    }

    /// Whose views the value `id` may hold.
    fn borrows(&self, id: CoreId) -> Owners {
        let mut out = Owners::new();
        self.views(id, &mut out);
        out
    }

    fn views(&self, id: CoreId, out: &mut Owners) {
        borrow::sources(self, id, out);
    }

    /// A call that is given a container to change and views to go with it keeps them: `xs.push(s.view())`. So does one
    /// that is moved a closure to go with it: `xs.push({ s.len() })`.
    fn kept(&mut self, id: CoreId) {
        let Kind::Call { f, args } = self.body.node(id).kind else { return };
        let header = match self.s.entities.header(f) {
            Some(Header::Function(h)) => Some(h),
            _ => None,
        };
        // (only what is moved in may be kept: a closure that is lent is only called)
        let closure = |i: usize, v: CoreId| {
            let ty = self.body.node(v).ty;
            ty != TypeId::INVALID
                && matches!(self.s.types.get(ty), crate::types::ty::Type::Fn { .. })
                && header.and_then(|h| h.params.get(i)).is_some_and(|p| p.mode == Mode::Move)
        };
        let args = self.body.args(args);
        for &arg in args {
            let Arg::Place(p) = arg else { continue };
            let Root::Local(l) = p.root else { continue };
            let views = crate::types::header::is_view_type(self.s, self.body.local(l).ty);
            let mut owners = Owners::new();
            for (i, &other) in args.iter().enumerate() {
                if let Arg::Value(v) = other
                    && (views || closure(i, v))
                {
                    self.views(v, &mut owners);
                }
            }
            self.hold(DropTarget::Local(l), owners);
        }
    }

    /// `path` of `target` is given a value again.
    fn assigned(&mut self, target: DropTarget, path: &[Step]) {
        if let Some(state) = &mut self.state {
            state.retain(|m| m.target != target || !(path.len() <= m.path.len() && overlap(path, &m.path)));
        }
    }

    fn unset(&self, target: DropTarget, path: &[Step]) -> bool {
        self.state.as_ref().is_some_and(|s| s.iter().any(|m| m.why == Why::Unset && m.target == target && overlap(&m.path, path)))
    }

    fn read_place(&mut self, place: Place) {
        let path = self.body.path_of(place);
        match place.root {
            Root::Local(l) => self.read(DropTarget::Local(l), &path, false),
            Root::Param(p) => self.read(DropTarget::Param(p), &path, false),
            Root::Global(_) | Root::Expr(_) => {}
        }
    }

    fn place_unset(&self, place: Place) -> bool {
        match place.root {
            Root::Local(l) => self.unset(DropTarget::Local(l), &self.body.path_of(place)),
            Root::Param(p) => self.unset(DropTarget::Param(p), &self.body.path_of(place)),
            Root::Global(_) | Root::Expr(_) => false,
        }
    }

    /// `place` is given a value, whole.
    fn write(&mut self, place: Place) {
        let path = self.body.path_of(place);
        match place.root {
            Root::Local(l) => self.assigned(DropTarget::Local(l), &path),
            Root::Param(p) => self.assigned(DropTarget::Param(p), &path),
            Root::Global(_) | Root::Expr(_) => {}
        }
    }

    /// Runs the loops until what a turn moves is known at their headers, then everything once more to report.
    fn solve(&mut self, graph: &Graph, entry: SmallVec<[Moved; 4]>) {
        let mut outs: Vec<State> = vec![None; graph.blocks.len()];
        if !graph.headers.is_empty() {
            self.report = false;
            // each turn can only add to the finite set of targets, so this ends
            let mut known = SmallVec::new();
            loop {
                let next = self.sweep(graph, &entry, &mut outs);
                if next == known {
                    break;
                }
                known = next;
            }
        }
        self.report = true;
        self.sweep(graph, &entry, &mut outs);
    }

    /// One pass over the blocks in order, giving how much reaches each loop header.
    fn sweep(&mut self, graph: &Graph, entry: &SmallVec<[Moved; 4]>, outs: &mut [State]) -> SmallVec<[Option<usize>; 4]> {
        let mut headers = SmallVec::new();
        for (i, block) in graph.blocks.iter().enumerate() {
            let mut state = (i == 0).then(|| entry.clone());
            for &pred in &block.preds {
                join(&mut state, &outs[pred]);
            }
            if graph.headers.contains(&i) {
                headers.push(state.as_ref().map(|s| s.len()));
            }
            self.state = state;
            for (at, event) in &block.events {
                if self.state.is_none() {
                    break;
                }
                self.at = *at;
                self.apply(event, outs);
            }
            outs[i] = self.state.take();
        }
        headers
    }

    fn apply(&mut self, event: &Event, outs: &[State]) {
        match *event {
            Event::Read { id, tag } => {
                if let Some((base, path)) = self.body.place_of(id) {
                    self.read(target_of(base), &path, tag);
                }
            }
            Event::ReadUnlessUnset(id) => {
                if let Some((base, path)) = self.body.place_of(id)
                    && !self.unset(target_of(base), &path)
                {
                    self.read(target_of(base), &path, false);
                }
            }
            Event::Place(p) => self.read_place(p),
            Event::PlaceUnlessUnset(p) => {
                if !self.place_unset(p) {
                    self.read_place(p);
                }
            }
            Event::Move { target, ref from, at } => self.moved(target, from, at),
            Event::Fold(id) => {
                for &(fold, target) in self.instance.map_or(&[][..], |i| &i.named) {
                    if fold == id {
                        self.moved(target, &[], self.body.node(id).at);
                    }
                }
            }
            Event::Let(id) => self.bind(id),
            Event::Assign(id) => {
                let Kind::Assign { place, value } = self.body.node(id).kind else { return };
                let target = match place.root {
                    Root::Local(l) => Some(DropTarget::Local(l)),
                    Root::Param(p) => Some(DropTarget::Param(p)),
                    Root::Global(_) | Root::Expr(_) => None,
                };
                if let Some(target) = target {
                    self.overwrites(target, &self.body.path_of(place), "is overwritten");
                }
                let owners = self.borrows(value);
                self.write(place);
                self.changed(place);
                if let Some(target) = target {
                    self.hold(target, owners);
                }
            }
            Event::Call(id) => {
                self.changes(id);
                self.kept(id);
            }
            Event::Written(p) => {
                self.changed(p);
                let reason = "is overwritten by `out` parameter";
                match p.root {
                    Root::Local(l) => self.overwrites(DropTarget::Local(l), &self.body.path_of(p), reason),
                    Root::Param(i) => self.overwrites(DropTarget::Param(i), &self.body.path_of(p), reason),
                    Root::Global(_) | Root::Expr(_) => {}
                }
                self.write(p);
            }
            Event::Undefined(id) => {
                let Kind::Undefined(local) = self.body.node(id).kind else { return };
                let target = DropTarget::Local(local);
                let (ty, at) = (self.body.local(local).ty, self.body.node(id).at);
                if let Some(state) = &mut self.state {
                    state.retain(|m| m.target != target);
                    state.push(Moved { why: Why::Unset, maybe: false, target, path: Path::new(), ty, at, owner: None, of: Path::new(), moves_only: false });
                }
            }
            Event::Rearm(target) => self.assigned(target, &[]),
            Event::Refine { value, index, holds } => self.refine(value, index, holds),
            Event::Leave { local, at, reason } => {
                // (the lowering's own locals say nothing, but in an instance's check)
                if self.instance.is_some() || self.body.local(local).name.is_some() {
                    let reason = reason.unwrap_or_else(|| self.going(local));
                    self.leaves(DropTarget::Local(local), at, reason);
                }
            }
            Event::LeaveParams(reason) => self.leave_params(reason),
            Event::Forget(ref locals) => self.forget(locals),
            Event::Return => self.returns(),
            Event::Sides { a, b, at } => self.sides(at, &outs[a], &outs[b]),
            Event::Turn(ref declared) => {
                if let Some(state) = &mut self.state {
                    state.retain(|m| !matches!(m.target, DropTarget::Local(l) if declared.contains(&l)));
                }
            }
            Event::Skippable { before, ref declared } => self.skippable(&outs[before], declared),
        }
    }

    fn bind(&mut self, id: CoreId) {
        let Kind::Let { local, value } = self.body.node(id).kind else { return };
        let mut owners = self.borrows(value);
        self.bound(local, value, &mut owners);
        self.assigned(DropTarget::Local(local), &[]);
        self.hold(DropTarget::Local(local), owners);
        // (a pattern's name is declared empty, and given its part next: that writes over nothing)
        let target = DropTarget::Local(local);
        if matches!(self.body.node(value).kind, Kind::Unit)
            && self.linear.iter().any(|l| l.target == target)
            && let Some(state) = &mut self.state
        {
            let (ty, at) = (self.body.local(local).ty, self.body.node(id).at);
            state.push(Moved { why: Why::Vacant, maybe: false, target, path: Path::new(), ty, at, owner: None, of: Path::new(), moves_only: false });
        }
    }

    /// Past `value is .variant`: on a side where the variant holds nothing linear, there is nothing to consume.
    fn refine(&mut self, value: CoreId, index: u32, holds: bool) {
        let Some((base, path)) = self.body.place_of(value) else { return };
        let target = target_of(base);
        let at = self.at;
        let linear = self.linear;
        let (Some(l), Some(state)) = (linear.iter().find(|l| l.target == target), &mut self.state) else { return };
        for p in &l.parts {
            let tested = Linear::path(p.key);
            if p.variants == 0 || index >= 64 || path.as_slice() != tested.as_slice() {
                continue;
            }
            let others = if holds { p.variants & (1 << index) } else { p.variants & !(1 << index) };
            if others == 0 && !consumed(state, target, tested) {
                state.push(Moved { why: Why::Vacant, maybe: false, target, path: path.clone(), ty: p.ty, at, owner: None, of: Path::new(), moves_only: false });
            }
        }
    }

    /// What only a turn consumes is left where the loop does not run.
    fn skippable(&mut self, before: &State, declared: &[LocalId]) {
        let Some(before) = before else { return };
        let linear = self.linear;
        let at = self.at;
        for l in linear {
            if self.guarded.contains(&l.target) || matches!(l.target, DropTarget::Local(x) if declared.contains(&x)) {
                continue;
            }
            for &Part { key, ty, .. } in &l.parts {
                let step = Linear::path(key);
                let Some(after) = &self.state else { return };
                let turn = after.iter().find(|m| m.target == l.target && m.maybe && m.why == Why::Moved);
                let Some(moved) = turn.map(|m| m.at) else { continue };
                if consumed(before, l.target, step) {
                    continue;
                }
                self.linear_problem(l.target, key, ty, at, moved, Why::SkippableLoop);
                for m in self.state.iter_mut().flatten().filter(|m| m.target == l.target) {
                    m.maybe = false;
                }
            }
        }
    }
}
