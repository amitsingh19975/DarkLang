//! What is read after it was moved, on the core: the lowering says where ownership is transferred (`MarkMoved`), so a
//! forward walk that follows the control flow finds every read that can come after it.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::core::{Arg, AssertLabel, Body, CoreId, CoreRange, DropTarget, DynSource, Kind, LocalId, LoopId, Place, Root};
use crate::ids::TypeId;
use crate::session::Session;

/// One part of a value taken from it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Field(IdentifierId),
    Element(u32),
    /// A variant's payload value: the tag, and the other variants' payloads, stay.
    Payload(u32, u32),
}

type Path = SmallVec<[Step; 2]>;

#[derive(Clone)]
struct Moved {
    target: DropTarget,
    /// The part moved: empty for the whole value.
    path: Path,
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
    found: SmallVec<[DropTarget; 4]>,
    /// Off while a loop is walked to learn what a turn moves.
    report: bool,
}

/// The targets some path reads after moving them, or a part of them.
pub(super) fn read_after_move(s: &Session, body: &Body) -> SmallVec<[DropTarget; 4]> {
    let mut pass = Moves {
        s,
        body,
        declared: SmallVec::new(),
        state: Some(SmallVec::new()),
        exits: SmallVec::new(),
        found: SmallVec::new(),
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
        if hit.is_some() && !self.found.contains(&target) {
            self.found.push(target);
        }
    }

    /// The value and the part of it `id` names, if it names one; the other operands it reads are walked.
    fn projection(&mut self, id: CoreId) -> Option<(DropTarget, Path)> {
        let (base, step) = match self.body.node(id).kind {
            Kind::Local(l) => return Some((DropTarget::Local(l), Path::new())),
            Kind::Param(p) => return Some((DropTarget::Param(p), Path::new())),
            Kind::Field { base, name } => (base, Step::Field(name)),
            Kind::Element { base, index } => (base, Step::Element(index)),
            Kind::Payload { value, index, field } => (value, Step::Payload(index, field)),
            _ => return None,
        };
        let (target, mut path) = self.projection(base)?;
        path.push(step);
        Some((target, path))
    }

    /// Reads `id` as the part of a value it names, or walks it.
    fn part(&mut self, id: CoreId, tag: bool) {
        match self.projection(id) {
            Some((target, path)) => self.read(target, &path, tag),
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
    fn moved(&mut self, target: DropTarget, from: &[CoreId]) {
        let mut paths: SmallVec<[(Path, TypeId); 2]> = SmallVec::new();
        for &value in from {
            if let Some((t, path)) = self.projection(value)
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
            for (path, _) in paths {
                if !state.iter().any(|m| m.target == target && m.path == path) {
                    state.push(Moved { target, path });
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

    fn place(&mut self, place: Place) {
        let path: Path = self.body.fields(place.fields).iter().map(|&f| Step::Field(f)).collect();
        match place.root {
            Root::Local(l) => self.read(DropTarget::Local(l), &path, false),
            Root::Param(p) => self.read(DropTarget::Param(p), &path, false),
            Root::Expr(e) => self.walk(e),
            Root::Global(_) => {}
        }
    }

    fn items(&mut self, range: CoreRange) {
        for i in range.as_usize_range() {
            self.walk(self.body.items[i]);
        }
    }

    fn args(&mut self, range: CoreRange) {
        for i in range.as_usize_range() {
            match self.body.args[i] {
                Arg::Value(v) => self.walk(v),
                Arg::Place(p) => self.place(p),
                Arg::Type(_)
                | Arg::KnownType(_)
                | Arg::Const { .. }
                | Arg::DefaultConst(_)
                | Arg::ModeBind { .. }
                | Arg::ModeForward { .. } => {}
            }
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

    fn walk(&mut self, id: CoreId) {
        if self.state.is_none() {
            return;
        }
        self.part(id, false);
    }

    fn walk_operands(&mut self, id: CoreId) {
        match &self.body.node(id).kind {
            Kind::Local(_) | Kind::Param(_) => {}
            Kind::MarkMoved(target) => self.moved(*target, &[]),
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
                let path: Path = self.body.fields(place.fields).iter().map(|&f| Step::Field(f)).collect();
                match place.root {
                    Root::Local(l) => self.assigned(DropTarget::Local(l), &path),
                    Root::Param(p) => self.assigned(DropTarget::Param(p), &path),
                    _ => self.place(place),
                }
            }
            Kind::If { cond, then, otherwise } => {
                let (then, otherwise) = (*then, *otherwise);
                self.walk(*cond);
                let from = self.state.clone();
                let mut after = self.branch(&from, |this| this.walk(then));
                let other = self.branch(&from, |this| {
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
            Kind::Call { args, .. } | Kind::CallClosure { args, .. } | Kind::MakeClosure { captures: args, .. } => {
                self.args(*args)
            }
            Kind::IndirectCall { callee, args } => {
                let args = *args;
                self.walk(*callee);
                self.args(args);
            }
            Kind::DynCall { receiver, args, .. } => {
                let args = *args;
                self.walk(*receiver);
                self.args(args);
            }
            Kind::Struct(items)
            | Kind::Tuple(items)
            | Kind::Array(items)
            | Kind::Variant { payload: items, .. }
            | Kind::CtBuiltin { args: items, .. }
            | Kind::VariadicSliceConcat { parts: items, .. } => self.items(*items),
            Kind::Block { stmts, value } => {
                let (stmts, value) = (*stmts, *value);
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
                                self.moved(target, &bound);
                            }
                        }
                        _ => {
                            bound.clear();
                            self.walk(stmt);
                        }
                    }
                }
                if let Some(v) = value {
                    self.walk(v);
                }
            }
            Kind::Union { value: v, .. }
            // (a part of what is not a local's)
            | Kind::Field { base: v, .. }
            | Kind::Element { base: v, .. }
            | Kind::ArrayElem { base: v, .. }
            | Kind::Payload { value: v, .. }
            | Kind::DynField { receiver: v, .. }
            | Kind::Deref(v)
            | Kind::AddrOf(v)
            | Kind::Not(v)
            | Kind::IntAssume(v)
            | Kind::IntBase(v)
            | Kind::IntHolds { val: v, .. }
            | Kind::VTableMeta { vtable: v, .. }
            | Kind::DynUpcast { source: v, .. } => self.walk(*v),
            Kind::Is { value, .. } => self.part(*value, true),
            Kind::ArrayIndex { base: a, index: b }
            | Kind::KeyPathGet { base: a, kp: b }
            | Kind::TypeCmp { lhs: a, rhs: b, .. }
            | Kind::Compare { a, b, .. }
            | Kind::GenOp { lhs: a, rhs: b, .. } => {
                let b = *b;
                self.walk(*a);
                self.walk(b);
            }
            Kind::KeyPathSet { place, kp, value } => {
                let (place, value) = (*place, *value);
                self.walk(*kp);
                self.walk(value);
                self.place(place);
            }
            Kind::SliceFromArray { array, .. } => {
                if let Some(a) = array {
                    self.walk(*a);
                }
            }
            Kind::TypeInfoField { ty_expr, .. } => {
                if let Some(e) = ty_expr {
                    self.walk(*e);
                }
            }
            Kind::MakeDyn { source, .. } => match source {
                DynSource::Place(p) => self.place(*p),
                DynSource::Value(v) => self.walk(*v),
            },
            Kind::Ir { values, .. } => {
                for &(_, v) in values.iter() {
                    self.walk(v);
                }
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
                self.moved(target, &[]);
            }
            // no operands (an outlined loop's are compile-time or places read each turn)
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
            | Kind::Lifting { .. }
            | Kind::Drop { .. } => {}
        }
    }
}
