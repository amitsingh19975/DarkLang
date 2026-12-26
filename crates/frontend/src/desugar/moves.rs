//! What is read after it was moved, on the core: the lowering says where ownership is transferred (`MarkMoved`), so a
//! forward walk that follows the control flow finds every read that can come after it.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::core::{AssertLabel, Body, CoreId, CoreRange, DropTarget, Kind, LocalId, LoopId, Place, Root};
use super::place::{Base, Operand, Path, Step, operands};
use crate::ids::TypeId;
use crate::session::Session;
use crate::syntax::NodeId;

#[derive(Clone)]
struct Moved {
    target: DropTarget,
    /// The part moved: empty for the whole value.
    path: Path,
    ty: TypeId,
    at: NodeId,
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
    pub moved: NodeId,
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

/// The parts moved on some path to here. `None`: this point is not reached.
type State = Option<SmallVec<[Moved; 4]>>;

struct Moves<'a> {
    s: &'a Session,
    body: &'a Body,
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
pub(super) fn read_after_move(s: &Session, body: &Body) -> Vec<MovedRead> {
    let mut pass = Moves {
        s,
        body,
        declared: SmallVec::new(),
        state: Some(SmallVec::new()),
        exits: SmallVec::new(),
        found: Vec::new(),
        at: body.node(body.root).at,
        report: true,
    };
    pass.walk(body.root);
    pass.found
}

fn join(into: &mut State, other: &State) {
    let Some(other) = other else { return };
    let into = into.get_or_insert_with(SmallVec::new);
    for moved in other {
        if !into.iter().any(|m| m.target == moved.target && m.path == moved.path) {
            into.push(moved.clone());
        }
    }
}

impl Moves<'_> {
    /// Reads the part `path` of `target`; a `tag` read looks at which variant it is, not at any payload.
    fn read(&mut self, target: DropTarget, path: &[Step], tag: bool) {
        let Some(state) = &self.state else { return };
        if !self.report {
            return;
        }
        let hit = state.iter().find(|m| {
            m.target == target && overlap(&m.path, path) && (!tag || m.path.len() <= path.len())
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
            });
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
        crate::types::header::is_copy_with_bounds(self.s, ty, &[])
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
        if let Some(state) = &mut self.state {
            for (path, ty) in paths {
                if !state.iter().any(|m| m.target == target && m.path == path) {
                    state.push(Moved { target, path, ty, at });
                }
            }
        }
    }

    /// `path` of `target` is given a value again.
    fn assigned(&mut self, target: DropTarget, path: &[Step]) {
        if let Some(state) = &mut self.state {
            state.retain(|m| m.target != target || !(path.len() <= m.path.len() && overlap(path, &m.path)));
        }
    }

    /// `place` is given a value, whole.
    fn write(&mut self, place: Place) {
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
        self.declared.push(SmallVec::new());
        let report = std::mem::replace(&mut self.report, false);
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
        self.declared.pop();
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
            Kind::MarkMoved(target) => self.moved(*target, &[], self.body.node(id).at),
            Kind::Let { local, value } => {
                let (local, value) = (*local, *value);
                self.walk(value);
                for declared in &mut self.declared {
                    declared.push(local);
                }
                self.assigned(DropTarget::Local(local), &[]);
            }
            Kind::Assign { place, value } => {
                let place = *place;
                self.walk(*value);
                self.write(place);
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
                join(&mut after, &other);
                self.state = after;
            }
            Kind::Scope { id, body } => {
                let (id, body) = (*id, *body);
                self.exits.push((id, None, None));
                self.walk(body);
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
                let state = self.state.take();
                if let Some((_, broke, _)) = self.exits.iter_mut().rev().find(|(id, ..)| id == to) {
                    join(broke, &state);
                }
            }
            Kind::Continue(to) => {
                let state = self.state.take();
                if let Some((_, _, next)) = self.exits.iter_mut().rev().find(|(id, ..)| id == to) {
                    join(next, &state);
                }
            }
            Kind::Return(value) => {
                if let Some(v) = value {
                    self.walk(*v);
                }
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
                self.stmts(stmts);
                if let Some(v) = value {
                    self.walk(v);
                }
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
            Kind::Drop { .. } | Kind::Lifting { .. } => {}
            _ => {
                let mut list = SmallVec::new();
                operands(self.s, self.body, id, &mut list);
                for operand in &list {
                    match *operand {
                        Operand::Value(v, _) | Operand::Part(v) | Operand::Receiver(v) => self.walk(v),
                        Operand::Place(p) => self.place(p),
                        Operand::Written(_) => {}
                    }
                }
                // (written by the call, once its arguments are read)
                for operand in list {
                    if let Operand::Written(p) = operand {
                        self.write(p);
                    }
                }
            }
        }
    }
}
