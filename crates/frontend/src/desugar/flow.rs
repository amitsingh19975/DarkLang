//! The flat control-flow graph of a body, built from the core (design: `place-checking.md`, section 5). Branches, loops,
//! `break`, `continue` and `return` are edges, so an analysis is a transfer function over events and a join: it does not
//! walk the tree itself. Blocks are numbered in the order the source runs, every edge but a loop's back one going up.

use smallvec::{SmallVec, smallvec};

use super::core::{Arg, AssertLabel, Body, CoreId, DropTarget, Kind, LocalId, LoopId, Place, Root};
use super::place::{Operand, operands};
use crate::session::Session;
use crate::syntax::NodeId;

pub(super) type BlockId = usize;

/// What happens at one point of a body.
pub(super) enum Event {
    /// The part of a value `id` names is read; `tag`: only which variant it is.
    Read { id: CoreId, tag: bool },
    /// The same, unless it has no value yet: it is viewed to be written.
    ReadUnlessUnset(CoreId),
    Place(Place),
    PlaceUnlessUnset(Place),
    /// `target` is moved, or the parts of it that `from` names.
    Move { target: DropTarget, from: SmallVec<[CoreId; 4]>, at: NodeId },
    /// A fold not typed until an instance is made: it takes what its source names.
    Fold(CoreId),
    /// A `Let`, its value read.
    Let(CoreId),
    /// An `Assign`, its value (and a place reached through an expression) read.
    Assign(CoreId),
    /// A call, its arguments read.
    Call(CoreId),
    /// A place given to an `out` parameter, at the end of the call.
    Written(Place),
    /// A local declared without a value.
    Undefined(CoreId),
    /// `target` is there again: a deferred consumer runs only where it was not moved.
    Rearm(DropTarget),
    /// The side of an `is` test on which `value` is, or is not, the variant `index`.
    Refine { value: CoreId, index: u32, holds: bool },
    /// A local's scope ends; no `reason`: its own block ends.
    Leave { local: LocalId, at: Option<NodeId>, reason: Option<&'static str> },
    LeaveParams(&'static str),
    /// These locals are gone.
    Forget(SmallVec<[LocalId; 8]>),
    Return,
    /// Two sides of a branch, which end in `a` and `b`, have met.
    Sides { a: BlockId, b: BlockId, at: NodeId },
    /// A turn of a loop starts without what the last one declared.
    Turn(SmallVec<[LocalId; 8]>),
    /// Past a loop that may not have run: `before` is where it was entered.
    Skippable { before: BlockId, declared: SmallVec<[LocalId; 8]> },
}

#[derive(Default)]
pub(super) struct Block {
    /// Each with where it is written.
    pub events: Vec<(NodeId, Event)>,
    pub preds: SmallVec<[BlockId; 2]>,
}

/// Block 0 is the entry; a block with no predecessor but it is never reached.
pub(super) struct Graph {
    pub blocks: Vec<Block>,
    /// The blocks a back edge reaches.
    pub headers: SmallVec<[BlockId; 4]>,
    end: BlockId,
    at: NodeId,
}

impl Graph {
    /// An event where the body runs off its end.
    pub fn push_end(&mut self, event: Event) {
        self.blocks[self.end].events.push((self.at, event));
    }
}

/// A loop or a `Scope` that is being built.
struct Exit {
    id: LoopId,
    /// The blocks that `break` out of it.
    breaks: SmallVec<[BlockId; 2]>,
    /// How many of `lets` were there before it.
    lets: usize,
    /// Of a loop: where `continue` goes, and how many scopes were around it.
    turn: Option<(BlockId, usize)>,
}

struct Builder<'a> {
    s: &'a Session,
    body: &'a Body,
    blocks: Vec<Block>,
    headers: SmallVec<[BlockId; 4]>,
    cur: BlockId,
    /// Where the node walked is written.
    at: NodeId,
    /// Per enclosing block: the locals declared in it so far.
    scopes: Vec<SmallVec<[LocalId; 4]>>,
    /// Every local declared in the blocks being walked.
    lets: Vec<LocalId>,
    exits: SmallVec<[Exit; 4]>,
    /// Per enclosing loop: the locals declared in it.
    declared: SmallVec<[SmallVec<[LocalId; 8]>; 2]>,
}

pub(super) fn build(s: &Session, body: &Body) -> Graph {
    let at = body.node(body.root).at;
    let mut builder = Builder {
        s,
        body,
        blocks: vec![Block::default()],
        headers: SmallVec::new(),
        cur: 0,
        at,
        scopes: Vec::new(),
        lets: Vec::new(),
        exits: SmallVec::new(),
        declared: SmallVec::new(),
    };
    builder.walk(body.root);
    Graph { blocks: builder.blocks, headers: builder.headers, end: builder.cur, at }
}

impl Builder<'_> {
    fn block(&mut self, preds: &[BlockId]) -> BlockId {
        self.blocks.push(Block { events: Vec::new(), preds: preds.into() });
        self.blocks.len() - 1
    }

    /// Goes on in a new block that `preds` lead to.
    fn enter(&mut self, preds: &[BlockId]) -> BlockId {
        self.cur = self.block(preds);
        self.cur
    }

    /// Nothing runs from here on.
    fn leave(&mut self) {
        self.enter(&[]);
    }

    fn emit(&mut self, event: Event) {
        self.blocks[self.cur].events.push((self.at, event));
    }

    /// Reads `id` as the part of a value it names, or walks it.
    fn part(&mut self, id: CoreId, tag: bool) {
        self.at = self.body.node(id).at;
        match self.body.place_of(id) {
            Some(_) => self.emit(Event::Read { id, tag }),
            None => self.node(id),
        }
    }

    fn walk(&mut self, id: CoreId) {
        self.part(id, false);
    }

    fn place(&mut self, place: Place) {
        match place.root {
            Root::Local(_) | Root::Param(_) => self.emit(Event::Place(place)),
            Root::Expr(e) => self.walk(e),
            Root::Global(_) => {}
        }
    }

    fn unless_unset(&mut self, id: CoreId) {
        self.at = self.body.node(id).at;
        self.emit(Event::ReadUnlessUnset(id));
    }

    /// What giving `place` a value reads: only a place reached through an expression reads anything.
    fn written_through(&mut self, place: Place) {
        let Root::Expr(e) = place.root else { return };
        // an element of an array with no value yet is written without the array being read
        if place.fields.as_usize_range().is_empty()
            && let Kind::ArrayIndex { base, index } = self.body.node(e).kind
            && self.body.place_of(base).is_some()
        {
            self.walk(index);
            return self.unless_unset(base);
        }
        self.walk(e);
    }

    /// The scopes from `depth` on end here, on the way out of them.
    fn leave_scopes(&mut self, depth: usize, at: NodeId, reason: &'static str) {
        let locals: SmallVec<[LocalId; 8]> =
            self.scopes.iter().skip(depth).rev().flat_map(|scope| scope.iter().rev().copied()).collect();
        for local in locals {
            self.emit(Event::Leave { local, at: Some(at), reason: Some(reason) });
        }
    }

    fn forget(&mut self, from: usize) {
        let gone: SmallVec<[LocalId; 8]> = self.lets.get(from..).unwrap_or_default().into();
        if !gone.is_empty() {
            self.emit(Event::Forget(gone));
        }
    }

    fn stmts(&mut self, stmts: super::core::CoreRange) {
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
                    let at = self.body.node(stmt).at;
                    self.emit(Event::Move { target, from: bound.clone(), at });
                }
                _ => {
                    bound.clear();
                    self.walk(stmt);
                }
            }
        }
    }

    /// Walks a condition, and gives the blocks it ends in where it holds and where it does not. A test that binds, `&&`
    /// and `||` are branches of their own, and only the side taken moves what it moves.
    fn cond(&mut self, id: CoreId) -> (BlockId, BlockId) {
        match self.body.node(id).kind {
            Kind::Bool(true) => (self.cur, self.block(&[])),
            Kind::Bool(false) => (self.block(&[]), self.cur),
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
                self.enter(&[holds]);
                let (on, off) = self.cond(then);
                self.enter(&[fails]);
                let (other_on, other_off) = self.cond(otherwise);
                (self.block(&[on, other_on]), self.block(&[off, other_off]))
            }
            Kind::Is { value, index } => {
                self.walk(id);
                let tested = self.cur;
                let [holds, fails] = [true, false].map(|holds| {
                    let side = self.enter(&[tested]);
                    self.emit(Event::Refine { value, index, holds });
                    side
                });
                (holds, fails)
            }
            _ => {
                self.walk(id);
                (self.cur, self.cur)
            }
        }
    }

    /// A loop: `turn` runs from its header and back to it.
    fn repeat(&mut self, id: LoopId, endless: bool, turn: impl FnOnce(&mut Self)) {
        let before = self.cur;
        let header = self.enter(&[before]);
        self.headers.push(header);
        self.declared.push(SmallVec::new());
        self.exits.push(Exit { id, breaks: SmallVec::new(), lets: self.lets.len(), turn: Some((header, self.scopes.len())) });
        self.enter(&[header]);
        turn(self);
        let end = self.cur;
        self.blocks[header].preds.push(end);
        let declared = self.declared.pop().unwrap_or_default();
        self.blocks[header].events.push((self.at, Event::Turn(declared.clone())));
        let mut after: SmallVec<[BlockId; 4]> = if endless { smallvec![] } else { smallvec![header, end] };
        if let Some(exit) = self.exits.pop() {
            after.extend(exit.breaks);
        }
        self.enter(&after);
        // what only a turn consumes is left where the loop does not run
        if !endless {
            self.emit(Event::Skippable { before, declared });
        }
    }

    /// `break` (`out`) or `continue`: the blocks left here end without coming back to their ends.
    fn jump(&mut self, to: LoopId, at: NodeId, out: bool) {
        let Some(found) = self.exits.iter().rposition(|exit| exit.id == to) else { return self.leave() };
        let (lets, turn) = (self.exits[found].lets, self.exits[found].turn);
        if let Some((_, depth)) = turn {
            let reason = if out { "is not consumed before `break`" } else { "is not consumed before `continue`" };
            self.leave_scopes(depth, at, reason);
        }
        let from = self.cur;
        if out {
            self.forget(lets);
            self.exits[found].breaks.push(from);
        } else if let Some((header, _)) = turn {
            self.blocks[header].preds.push(from);
        }
        self.leave();
    }

    fn node(&mut self, id: CoreId) {
        let body = self.body;
        let at = body.node(id).at;
        match &body.node(id).kind {
            Kind::Local(_) | Kind::Param(_) | Kind::Drop { .. } | Kind::Lifting { .. } => {}
            Kind::Fold { .. } => self.emit(Event::Fold(id)),
            Kind::MarkMoved(target) => self.emit(Event::Move { target: *target, from: SmallVec::new(), at }),
            Kind::Let { local, value } => {
                self.walk(*value);
                self.lets.push(*local);
                for declared in &mut self.declared {
                    declared.push(*local);
                }
                if let Some(scope) = self.scopes.last_mut() {
                    scope.push(*local);
                }
                self.emit(Event::Let(id));
            }
            Kind::Assign { place, value } => {
                self.walk(*value);
                self.at = at;
                self.written_through(*place);
                self.at = at;
                self.emit(Event::Assign(id));
            }
            Kind::If { cond, then, otherwise } => {
                let (holds, fails) = self.cond(*cond);
                self.enter(&[holds]);
                self.walk(*then);
                let a = self.cur;
                self.enter(&[fails]);
                if let Some(e) = otherwise {
                    self.walk(*e);
                }
                let b = self.cur;
                self.enter(&[a, b]);
                self.emit(Event::Sides { a, b, at });
            }
            Kind::Scope { id: scope, body: inner } => {
                self.exits.push(Exit { id: *scope, breaks: SmallVec::new(), lets: self.lets.len(), turn: None });
                self.walk(*inner);
                if let Some(exit) = self.exits.pop()
                    && !exit.breaks.is_empty()
                {
                    let mut preds: SmallVec<[BlockId; 4]> = smallvec![self.cur];
                    preds.extend(exit.breaks);
                    self.enter(&preds);
                }
            }
            Kind::While { id, cond, body: inner, exits } => {
                let (cond, inner) = (*cond, *inner);
                self.repeat(*id, cond.is_none() && *exits, |this| {
                    if let Some(c) = cond {
                        this.walk(c);
                    }
                    this.walk(inner);
                });
            }
            Kind::Counted { id, start, end, body: inner, .. } => {
                self.walk(*start);
                self.walk(*end);
                let inner = *inner;
                self.repeat(*id, false, |this| this.walk(inner));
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
                self.jump(*to, at, true);
            }
            Kind::Continue(to) => self.jump(*to, at, false),
            Kind::Return(value) => {
                if let Some(v) = value {
                    self.walk(*v);
                }
                self.at = at;
                self.emit(Event::Return);
                self.leave_scopes(0, at, "is not consumed before returning");
                self.emit(Event::LeaveParams("is not consumed before returning"));
                self.leave();
            }
            Kind::Yield(value) => {
                if let Some(v) = value {
                    self.walk(*v);
                }
            }
            Kind::Unreachable => self.leave(),
            Kind::Panic { msg } => {
                if let Some(m) = msg {
                    self.walk(*m);
                }
                self.leave();
            }
            Kind::Block { stmts, value } => {
                self.scopes.push(SmallVec::new());
                let outer = self.lets.len();
                self.stmts(*stmts);
                if let Some(v) = value {
                    self.walk(*v);
                }
                let scope = self.scopes.pop().unwrap_or_default();
                for local in scope.into_iter().rev() {
                    self.emit(Event::Leave { local, at: None, reason: None });
                }
                self.forget(outer);
                self.lets.truncate(outer);
            }
            Kind::Is { value, .. } => self.part(*value, true),
            Kind::KeyPathSet { place, kp, value } => {
                self.walk(*kp);
                self.walk(*value);
                self.place(*place);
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
            Kind::IfAlive { target, body: inner } => {
                self.emit(Event::Rearm(*target));
                self.walk(*inner);
                self.emit(Event::Move { target: *target, from: SmallVec::new(), at });
            }
            Kind::Undefined(_) => self.emit(Event::Undefined(id)),
            _ => self.operands(id),
        }
    }

    /// A node that only reads its operands, or is a call.
    fn operands(&mut self, id: CoreId) {
        let mut list = SmallVec::new();
        operands(self.s, self.body, id, &mut list);
        for operand in &list {
            match *operand {
                Operand::Value(v, _) | Operand::Part(v) | Operand::Receiver(v) => self.walk(v),
                Operand::Place(p) => self.place(p),
                Operand::Written(_) => {}
                // a view handed to what writes its elements: an array with no value yet may be viewed for that
                Operand::Filled(view) => match self.body.node(view).kind {
                    Kind::SliceFromArray { array: Some(array), .. } if self.body.place_of(array).is_some() => {
                        self.unless_unset(array)
                    }
                    _ => self.walk(view),
                },
                Operand::Lent(p) => match p.root {
                    Root::Local(_) | Root::Param(_) => self.emit(Event::PlaceUnlessUnset(p)),
                    Root::Global(_) | Root::Expr(_) => self.place(p),
                },
            }
        }
        if let Kind::Call { args, .. } | Kind::DynCall { args, .. } | Kind::IndirectCall { args, .. } = self.body.node(id).kind
            && self.body.args(args).iter().any(|a| matches!(a, Arg::Place(_) | Arg::Value(_)))
        {
            self.emit(Event::Call(id));
        }
        // (written by the call, once its arguments are read)
        for operand in list {
            if let Operand::Written(p) = operand {
                self.written_through(p);
                self.emit(Event::Written(p));
            }
        }
    }
}
