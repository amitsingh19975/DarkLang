//! What is read after it was moved, on the core: the lowering says where ownership is transferred (`MarkMoved`), so a
//! forward walk that follows the control flow finds every read that can come after it.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::core::{Arg, AssertLabel, Body, CoreId, CoreRange, DropTarget, Kind, LocalId, LoopId, Place, Root};
use super::linear::{Linear, Part};
use super::place::{Base, Operand, Path, Step, operands};
use crate::ids::TypeId;
use crate::session::Session;
use crate::syntax::NodeId;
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
    /// Per enclosing block: the named locals declared in it.
    scopes: Vec<SmallVec<[LocalId; 4]>>,
    /// Every local declared in the blocks being walked, the lowering's own too.
    lets: Vec<LocalId>,
    /// Per enclosing loop or scope: how many of `lets` were there before it.
    exit_lets: SmallVec<[(LoopId, usize); 4]>,
    /// Per enclosing loop: how many scopes were around it.
    loop_scopes: SmallVec<[(LoopId, usize); 2]>,
    /// The targets a deferred consumer takes where nothing else did.
    guarded: SmallVec<[DropTarget; 2]>,
    /// Per enclosing loop: the locals declared in it, which each turn starts without.
    declared: SmallVec<[SmallVec<[LocalId; 8]>; 2]>,
    state: State,
    /// Per enclosing loop or scope: what reaches its end by `break`, and its next turn by `continue`.
    exits: SmallVec<[(LoopId, State, State); 4]>,
    found: Vec<MovedRead>,
    /// Where the node walked is written.
    at: NodeId,
    /// Off while a loop is walked to learn what a turn moves.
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
    let entry = unset
        .iter()
        .map(|&p| Moved { why: Why::Unset, maybe: false, target: DropTarget::Param(p), path: Path::new(), ty: TypeId::INVALID, at: body.node(body.root).at, owner: None, of: Path::new(), moves_only: false })
        .collect();
    let mut pass = Moves {
        s,
        body,
        declared: SmallVec::new(),
        state: Some(entry),
        exits: SmallVec::new(),
        found: Vec::new(),
        at: body.node(body.root).at,
        report: true,
        linear,
        instance,
        scopes: Vec::new(),
        lets: Vec::new(),
        exit_lets: SmallVec::new(),
        loop_scopes: SmallVec::new(),
        guarded: body
            .nodes
            .iter()
            .filter_map(|n| match n.kind {
                Kind::IfAlive { target, .. } => Some(target),
                _ => None,
            })
            .collect(),
    };
    pass.walk(body.root);
    pass.at = body.node(body.root).at;
    pass.returns();
    // (what is left of the parameters goes where the body ends)
    if ends {
        pass.leave_params("goes out of scope");
    }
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

    /// What the scopes from `depth` on declare goes away at `at`.
    fn leave_scopes(&mut self, depth: usize, at: NodeId, reason: &'static str) {
        let locals: SmallVec<[LocalId; 8]> =
            self.scopes.iter().skip(depth).rev().flat_map(|scope| scope.iter().rev().copied()).collect();
        for local in locals {
            self.leaves(DropTarget::Local(local), Some(at), reason);
        }
    }

    /// The locals of `lets` from `from` on are gone, and say nothing where this path meets another (what they viewed
    /// stays: a block's value may still be it).
    fn forget(&mut self, from: usize) {
        let gone = self.lets.get(from..).unwrap_or_default();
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

    /// Reads `id` as the part of a value it names, or walks it.
    fn part(&mut self, id: CoreId, tag: bool) {
        self.at = self.body.node(id).at;
        match self.body.place_of(id) {
            Some((base, path)) => self.read(target_of(base), &path, tag),
            None => self.walk_operands(id),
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
                None => self.views(v, out),
            },
            Arg::Place(p) => match p.root {
                Root::Local(l) => self.lends(DropTarget::Local(l), self.body.local(l).ty, self.body.path_of(p), out),
                Root::Param(i) => self.lends(DropTarget::Param(i), p.ty, self.body.path_of(p), out),
                Root::Global(_) | Root::Expr(_) => {}
            },
            _ => {}
        }
    }

    /// Whose views the value `id` may hold.
    fn borrows(&self, id: CoreId) -> Owners {
        let mut out = Owners::new();
        self.views(id, &mut out);
        out
    }

    fn views(&self, id: CoreId, out: &mut Owners) {
        let node = self.body.node(id);
        let is_view = |ty: TypeId| ty != TypeId::INVALID && crate::types::header::is_view_type(self.s, ty);
        match &node.kind {
            // (a block's or a branch's value is where the views come from, whatever the node's type says)
            Kind::Block { value: Some(value), .. } => self.views(*value, out),
            Kind::If { then, otherwise, .. } => {
                self.views(*then, out);
                if let Some(e) = otherwise {
                    self.views(*e, out);
                }
            }
            Kind::Scope { id, .. } => {
                for n in &self.body.nodes {
                    if let Kind::Break { to, value: Some(v) } = n.kind
                        && to == *id
                    {
                        self.views(v, out);
                    }
                }
            }
            // (a function value's type says nothing of what it captured)
            Kind::MakeClosure { closure, captures } => {
                let by_ref = self.body.closures.get(*closure as usize).map(|c| &c.captures);
                for (i, &arg) in self.body.args(*captures).iter().enumerate() {
                    match arg {
                        Arg::Value(v) => self.views(v, out),
                        _ if by_ref.and_then(|c| c.get(i)).is_some_and(|c| c.by_ref) => self.captured(arg, out),
                        _ => {}
                    }
                }
            }
            // (a function value copied or moved on still holds what was captured)
            Kind::Local(_) | Kind::Param(_) | Kind::Field { .. } | Kind::Element { .. } | Kind::Payload { .. }
                if !is_view(node.ty) && node.ty != TypeId::INVALID && matches!(self.s.types.get(node.ty), crate::types::ty::Type::Fn { .. }) =>
            {
                if let Some((base, _)) = self.body.place_of(id) {
                    self.held(target_of(base), out);
                }
            }
            _ if !is_view(node.ty) => {}
            Kind::Local(_) | Kind::Param(_) | Kind::Field { .. } | Kind::Element { .. } | Kind::Payload { .. } => {
                if let Some((base, _)) = self.body.place_of(id) {
                    // (a part of a view is a view of the same, not of the holder)
                    self.held(target_of(base), out);
                } else if let Kind::Field { base, .. } | Kind::Element { base, .. } | Kind::Payload { value: base, .. } = node.kind {
                    self.views(base, out);
                }
            }
            Kind::Call { f, args } => {
                let Some(Header::Function(h)) = self.s.entities.header(*f) else { return };
                if let ResultRegionResolution::Params(from) = h.resolve_result_regions(self.s, None, Some(node.ty)) {
                    for i in from {
                        if let Some(&arg) = self.body.args(*args).get(i as usize) {
                            self.source(arg, out);
                        }
                    }
                }
            }
            // (nothing says what such a result views: any argument, and what the function value holds)
            Kind::IndirectCall { callee, args } => {
                self.views(*callee, out);
                for &arg in self.body.args(*args) {
                    self.source(arg, out);
                }
            }
            // (the receiver, as a method's result is of its `self`)
            Kind::DynCall { receiver, .. } => self.source(Arg::Value(*receiver), out),
            Kind::Struct(items) | Kind::Tuple(items) | Kind::Array(items) | Kind::Variant { payload: items, .. } => {
                for &item in self.body.items(*items) {
                    self.views(item, out);
                }
            }
            Kind::Union { value, .. } => self.views(*value, out),
            Kind::SliceFromArray { array: Some(array), .. } => self.source(Arg::Value(*array), out),
            _ => {}
        }
    }

    /// A call that is given a container to change and views to go with it keeps them: `xs.push(s.view())`.
    fn kept(&mut self, id: CoreId) {
        let Kind::Call { args, .. } = self.body.node(id).kind else { return };
        let args = self.body.args(args);
        for &arg in args {
            let Arg::Place(p) = arg else { continue };
            let Root::Local(l) = p.root else { continue };
            if !crate::types::header::is_view_type(self.s, self.body.local(l).ty) {
                continue;
            }
            let mut owners = Owners::new();
            for &other in args {
                if let Arg::Value(v) = other {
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

    /// A view handed to what writes its elements: an array with no value yet may be viewed for that.
    fn filled(&mut self, view: CoreId) {
        if let Kind::SliceFromArray { array: Some(array), .. } = self.body.node(view).kind
            && let Some((root, path)) = self.body.place_of(array)
            && self.unset(target_of(root), &path)
        {
            return;
        }
        self.walk(view);
    }

    fn unset(&self, target: DropTarget, path: &[Step]) -> bool {
        self.state.as_ref().is_some_and(|s| s.iter().any(|m| m.why == Why::Unset && m.target == target && overlap(&m.path, path)))
    }

    /// `place` is given a value, whole.
    fn write(&mut self, place: Place) {
        // an element of an array with no value yet is written without the array being read
        if let Root::Expr(e) = place.root
            && place.fields.as_usize_range().is_empty()
            && let Kind::ArrayIndex { base, index } = self.body.node(e).kind
            && let Some((root, path)) = self.body.place_of(base)
            && self.unset(target_of(root), &path)
        {
            return self.walk(index);
        }
        let path = self.body.path_of(place);
        match place.root {
            Root::Local(l) => self.assigned(DropTarget::Local(l), &path),
            Root::Param(p) => self.assigned(DropTarget::Param(p), &path),
            _ => self.place(place),
        }
    }

    fn place(&mut self, place: Place) {
        let path = self.body.path_of(place);
        match place.root {
            Root::Local(l) => self.read(DropTarget::Local(l), &path, false),
            Root::Param(p) => self.read(DropTarget::Param(p), &path, false),
            Root::Expr(e) => self.walk(e),
            Root::Global(_) => {}
        }
    }

    /// Walks a path of its own from `from`, and gives where it ends.
    fn branch(&mut self, from: &State, walk: impl FnOnce(&mut Self)) -> State {
        self.state = from.clone();
        walk(self);
        self.state.take()
    }

    /// A loop: walked until what a turn moves is known at its start, then once more to report.
    fn repeat(&mut self, id: LoopId, endless: bool, turn: impl Fn(&mut Self)) {
        let mut entry = self.state.take();
        let before_loop = entry.clone();
        self.declared.push(SmallVec::new());
        self.loop_scopes.push((id, self.scopes.len()));
        let report = std::mem::replace(&mut self.report, false);
        self.exit_lets.push((id, self.lets.len()));
        // each turn can only add to the finite set of targets, so this ends
        loop {
            self.exits.push((id, None, None));
            let mut end = self.branch(&entry, &turn);
            let Some((_, _, next)) = self.exits.pop() else { break };
            join(&mut end, &next);
            let before = entry.as_ref().map_or(0, |s| s.len());
            join(&mut entry, &end);
            if entry.as_ref().map_or(0, |s| s.len()) == before {
                break;
            }
        }
        self.report = report;
        // what a turn declares is not there at the start of the next
        if let (Some(state), Some(declared)) = (&mut entry, self.declared.last()) {
            state.retain(|m| !matches!(m.target, DropTarget::Local(l) if declared.contains(&l)));
        }
        self.exits.push((id, None, None));
        let end = self.branch(&entry, &turn);
        let mut after = if endless { None } else { entry };
        if !endless {
            join(&mut after, &end);
        }
        if let Some((_, broke, _)) = self.exits.pop() {
            join(&mut after, &broke);
        }
        self.loop_scopes.pop();
        self.exit_lets.pop();
        let declared = self.declared.pop().unwrap_or_default();
        // what only a turn consumes is left where the loop does not run
        if !endless && let (Some(before), Some(after)) = (&before_loop, &mut after) {
            let linear = self.linear;
            for l in linear {
                if self.guarded.contains(&l.target) || matches!(l.target, DropTarget::Local(x) if declared.contains(&x)) {
                    continue;
                }
                for &Part { key, ty, .. } in &l.parts {
                    let step = Linear::path(key);
                    let turn = after.iter().find(|m| m.target == l.target && m.maybe && m.why == Why::Moved);
                    let Some(moved) = turn.map(|m| m.at) else { continue };
                    if consumed(before, l.target, step) {
                        continue;
                    }
                    let at = self.at;
                    self.linear_problem(l.target, key, ty, at, moved, Why::SkippableLoop);
                    for m in after.iter_mut().filter(|m| m.target == l.target) {
                        m.maybe = false;
                    }
                }
            }
        }
        self.state = after;
    }

    fn stmts(&mut self, stmts: CoreRange) {
        // what the lets just before a move bound says which part moved
        let mut bound: SmallVec<[CoreId; 4]> = SmallVec::new();
        for i in stmts.as_usize_range() {
            let stmt = self.body.items[i];
            match self.body.node(stmt).kind {
                Kind::Let { value, .. } => {
                    bound.push(value);
                    self.walk(stmt);
                }
                Kind::MarkMoved(target) => {
                    if self.state.is_some() {
                        self.moved(target, &bound, self.body.node(stmt).at);
                    }
                }
                _ => {
                    bound.clear();
                    self.walk(stmt);
                }
            }
        }
    }

    /// Walks a condition: what is moved where it holds, and where it does not. A test that binds, `&&` and `||` are
    /// branches of their own, and only the side taken moves what it moves.
    fn cond(&mut self, id: CoreId) -> (State, State) {
        if self.state.is_none() {
            return (None, None);
        }
        match self.body.node(id).kind {
            Kind::Bool(true) => (self.state.take(), None),
            Kind::Bool(false) => (None, self.state.take()),
            Kind::Not(v) => {
                let (holds, fails) = self.cond(v);
                (fails, holds)
            }
            Kind::Block { stmts, value: Some(value) } => {
                self.stmts(stmts);
                self.cond(value)
            }
            Kind::If { cond, then, otherwise: Some(otherwise) } => {
                let (holds, fails) = self.cond(cond);
                self.state = holds;
                let (mut on, mut off) = self.cond(then);
                self.state = fails;
                let (other_on, other_off) = self.cond(otherwise);
                join(&mut on, &other_on);
                join(&mut off, &other_off);
                (on, off)
            }
            Kind::Is { value, index } => {
                self.walk(id);
                let (mut holds, mut fails) = (self.state.clone(), self.state.take());
                if let Some((base, path)) = self.body.place_of(value) {
                    let target = target_of(base);
                    if let Some(l) = self.linear.iter().find(|l| l.target == target) {
                        for p in &l.parts {
                            let tested = Linear::path(p.key);
                            if p.variants == 0 || index >= 64 || path.as_slice() != tested.as_slice() {
                                continue;
                            }
                            let vacant = Moved { why: Why::Vacant, maybe: false, target, path: path.clone(), ty: p.ty, at: self.at, owner: None, of: Path::new(), moves_only: false };
                            if p.variants & (1 << index) == 0
                                && let Some(holds) = &mut holds
                                && !consumed(holds, target, tested)
                            {
                                holds.push(vacant.clone());
                            }
                            if p.variants & !(1 << index) == 0
                                && let Some(fails) = &mut fails
                                && !consumed(fails, target, tested)
                            {
                                fails.push(vacant);
                            }
                        }
                    }
                }
                (holds, fails)
            }
            _ => {
                self.walk(id);
                (self.state.clone(), self.state.take())
            }
        }
    }

    fn walk(&mut self, id: CoreId) {
        if self.state.is_none() {
            return;
        }
        self.part(id, false);
    }

    fn walk_operands(&mut self, id: CoreId) {
        match &self.body.node(id).kind {
            Kind::Local(_) | Kind::Param(_) => {}
            Kind::Fold { .. } => {
                for &(fold, target) in self.instance.map_or(&[][..], |i| &i.named) {
                    if fold == id {
                        self.moved(target, &[], self.body.node(id).at);
                    }
                }
            }
            Kind::MarkMoved(target) => self.moved(*target, &[], self.body.node(id).at),
            Kind::Let { local, value } => {
                let (local, value) = (*local, *value);
                self.walk(value);
                self.lets.push(local);
                for declared in &mut self.declared {
                    declared.push(local);
                }
                if let Some(scope) = self.scopes.last_mut()
                    && (self.instance.is_some() || self.body.local(local).name.is_some())
                {
                    scope.push(local);
                }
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
            Kind::Assign { place, value } => {
                let place = *place;
                self.walk(*value);
                self.at = self.body.node(id).at;
                match place.root {
                    Root::Local(l) => self.overwrites(DropTarget::Local(l), &self.body.path_of(place), "is overwritten"),
                    Root::Param(p) => self.overwrites(DropTarget::Param(p), &self.body.path_of(place), "is overwritten"),
                    Root::Global(_) | Root::Expr(_) => {}
                }
                let owners = self.borrows(*value);
                self.write(place);
                self.changed(place);
                match place.root {
                    Root::Local(l) => self.hold(DropTarget::Local(l), owners),
                    Root::Param(p) => self.hold(DropTarget::Param(p), owners),
                    Root::Global(_) | Root::Expr(_) => {}
                }
            }
            Kind::If { cond, then, otherwise } => {
                let (then, otherwise) = (*then, *otherwise);
                let (holds, fails) = self.cond(*cond);
                let mut after = self.branch(&holds, |this| this.walk(then));
                let other = self.branch(&fails, |this| {
                    if let Some(e) = otherwise {
                        this.walk(e);
                    }
                });
                self.sides(self.body.node(id).at, &after, &other);
                join(&mut after, &other);
                self.state = after;
            }
            Kind::Scope { id, body } => {
                let (id, body) = (*id, *body);
                self.exits.push((id, None, None));
                self.exit_lets.push((id, self.lets.len()));
                self.walk(body);
                self.exit_lets.pop();
                if let Some((_, broke, _)) = self.exits.pop() {
                    join(&mut self.state, &broke);
                }
            }
            Kind::While { id, cond, body, exits } => {
                let (id, cond, body, endless) = (*id, *cond, *body, cond.is_none() && *exits);
                self.repeat(id, endless, |this| {
                    if let Some(c) = cond {
                        this.walk(c);
                    }
                    this.walk(body);
                });
            }
            Kind::Counted { id, start, end, body, .. } => {
                let (id, body) = (*id, *body);
                self.walk(*start);
                self.walk(*end);
                self.repeat(id, false, |this| this.walk(body));
            }
            Kind::Parallel(p) => {
                for axis in p.axes.iter() {
                    self.walk(axis.start);
                    self.walk(axis.end);
                }
                self.walk(p.body);
            }
            Kind::Break { to, value } => {
                if let Some(v) = value {
                    self.walk(*v);
                }
                if let Some(&(_, depth)) = self.loop_scopes.iter().rev().find(|(loop_, _)| loop_ == to) {
                    self.leave_scopes(depth, self.body.node(id).at, "is not consumed before `break`");
                }
                // (the blocks left here end without coming back to their ends)
                if let Some(&(_, depth)) = self.exit_lets.iter().rev().find(|(scope, _)| scope == to) {
                    self.forget(depth);
                }
                let state = self.state.take();
                if let Some((_, broke, _)) = self.exits.iter_mut().rev().find(|(id, ..)| id == to) {
                    join(broke, &state);
                }
            }
            Kind::Continue(to) => {
                if let Some(&(_, depth)) = self.loop_scopes.iter().rev().find(|(loop_, _)| loop_ == to) {
                    self.leave_scopes(depth, self.body.node(id).at, "is not consumed before `continue`");
                }
                let state = self.state.take();
                if let Some((_, _, next)) = self.exits.iter_mut().rev().find(|(id, ..)| id == to) {
                    join(next, &state);
                }
            }
            Kind::Return(value) => {
                if let Some(v) = value {
                    self.walk(*v);
                }
                self.at = self.body.node(id).at;
                self.returns();
                self.leave_scopes(0, self.at, "is not consumed before returning");
                self.leave_params("is not consumed before returning");
                self.state = None;
            }
            Kind::Yield(value) => {
                if let Some(v) = value {
                    self.walk(*v);
                }
            }
            Kind::Unreachable => self.state = None,
            Kind::Panic { msg } => {
                if let Some(m) = msg {
                    self.walk(*m);
                }
                self.state = None;
            }
            Kind::Block { stmts, value } => {
                let (stmts, value) = (*stmts, *value);
                self.scopes.push(SmallVec::new());
                let outer = self.lets.len();
                self.stmts(stmts);
                if let Some(v) = value {
                    self.walk(v);
                }
                let scope = self.scopes.pop().unwrap_or_default();
                for local in scope.into_iter().rev() {
                    let reason = self.going(local);
                    self.leaves(DropTarget::Local(local), None, reason);
                }
                self.forget(outer);
                self.lets.truncate(outer);
            }
            Kind::Is { value, .. } => self.part(*value, true),
            Kind::KeyPathSet { place, kp, value } => {
                let (place, value) = (*place, *value);
                self.walk(*kp);
                self.walk(value);
                self.place(place);
            }
            Kind::Assert { cond, msg, labels, .. } => {
                self.walk(*cond);
                if let Some(m) = msg {
                    self.walk(*m);
                }
                for label in labels.iter() {
                    if let AssertLabel::Value { val, .. } = label {
                        self.walk(*val);
                    }
                }
            }
            // runs only where the value was not moved, and takes it
            Kind::IfAlive { target, body } => {
                let (target, body) = (*target, *body);
                self.assigned(target, &[]);
                self.walk(body);
                self.moved(target, &[], self.body.node(id).at);
            }
            Kind::Undefined(local) => {
                let target = DropTarget::Local(*local);
                let (ty, at) = (self.body.local(*local).ty, self.body.node(id).at);
                if let Some(state) = &mut self.state {
                    state.retain(|m| m.target != target);
                    state.push(Moved { why: Why::Unset, maybe: false, target, path: Path::new(), ty, at, owner: None, of: Path::new(), moves_only: false });
                }
            }
            Kind::Drop { .. } | Kind::Lifting { .. } => {}
            _ => {
                let mut list = SmallVec::new();
                operands(self.s, self.body, id, &mut list);
                for operand in &list {
                    match *operand {
                        Operand::Value(v, _) | Operand::Part(v) | Operand::Receiver(v) => self.walk(v),
                        Operand::Place(p) => self.place(p),
                        Operand::Written(_) => {}
                        Operand::Filled(v) => self.filled(v),
                        Operand::Lent(p) => {
                            let unset = match p.root {
                                Root::Local(l) => self.unset(DropTarget::Local(l), &self.body.path_of(p)),
                                Root::Param(i) => self.unset(DropTarget::Param(i), &self.body.path_of(p)),
                                Root::Global(_) | Root::Expr(_) => false,
                            };
                            if !unset {
                                self.place(p);
                            }
                        }
                    }
                }
                self.changes(id);
                self.kept(id);
                // (written by the call, once its arguments are read)
                for operand in list {
                    if let Operand::Written(p) = operand {
                        self.changed(p);
                        match p.root {
                            Root::Local(l) => self.overwrites(DropTarget::Local(l), &self.body.path_of(p), "is overwritten by `out` parameter"),
                            Root::Param(i) => self.overwrites(DropTarget::Param(i), &self.body.path_of(p), "is overwritten by `out` parameter"),
                            Root::Global(_) | Root::Expr(_) => {}
                        }
                        self.write(p);
                    }
                }
            }
        }
    }
}
