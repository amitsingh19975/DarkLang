//! Conditions whose `is` tests bind names. Each such test is a test followed by a `let` in what it guards, so a name is
//! declared exactly where it lives:
//!
//! ```text
//! if x is .some(v) && v > 0 { a } else { b }
//! s@ { if x is .some { let v; if v > 0 { break@s a } }  b }
//! ```

use smallvec::SmallVec;

use super::core::{CoreId, Kind, LoopId};
use super::{Desugarer, Tests, strip_parens};
use crate::ids::TypeId;
use crate::syntax::{NodeId, NodeKind as K};

/// One part of a condition that must hold.
#[derive(Clone, Copy)]
pub(super) enum Link {
    /// The `is` (or `!is`) test whose pattern matches.
    Match(NodeId),
    /// Any other condition, or its negation.
    Test { node: NodeId, negated: bool },
}

pub(super) type Links = SmallVec<[Link; 4]>;

/// A link lowered: what runs first, the test, and what is declared where it holds.
pub(super) struct Level {
    pre: Vec<CoreId>,
    cond: CoreId,
    lets: SmallVec<[CoreId; 4]>,
}

pub(super) type Levels = SmallVec<[Level; 2]>;

impl<'a> Desugarer<'a> {
    /// The links of `c` where it is `holds`: `a && b` is both, and so is `a || b` where it is false.
    fn links(&self, c: NodeId, holds: bool, out: &mut Links) {
        let t = self.tree;
        let c = strip_parens(t, c);
        match t.kind(c) {
            K::Binary if t.nodes(c).count() == 2
                && self.ident(c) == Some(if holds { self.s.common.and_and } else { self.s.common.or_or }) =>
            {
                for operand in t.nodes(c) {
                    self.links(operand, holds, out);
                }
            }
            K::Prefix if t.token(c).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.bang) => {
                self.links(t.child(c, 0), !holds, out);
            }
            K::Is if holds => out.push(Link::Match(c)),
            K::NotIs if !holds => out.push(Link::Match(c)),
            _ => out.push(Link::Test { node: c, negated: !holds }),
        }
    }

    /// The links of a condition that binds names, and whether they hold where it is false (`x !is .some(v)`).
    pub(super) fn binding_links(&self, c: NodeId) -> Option<(Links, bool)> {
        let t = self.tree;
        [true, false].into_iter().find_map(|holds| {
            let mut links = Links::new();
            self.links(c, holds, &mut links);
            let binds = links.iter().any(|&l| matches!(l, Link::Match(n) if super::control::has_binding(t, t.child(n, 1))));
            binds.then_some((links, !holds))
        })
    }

    /// The level of `x is p`.
    fn match_level(&mut self, n: NodeId) -> Result<Level, String> {
        let t = self.tree;
        let bool_ty = self.bool_ty();
        let mut pre = Vec::new();
        let mut tests = Tests::default();
        // `path.extract(x) is .some(p)` is `x` being that variant and `p` its payload: no `Option` is made, which for a
        // payload that is a view (a `str`) would be a borrowed buffer stored where it may not be
        let (subject, subject_ty) = match self.extracted(t.child(n, 0), t.child(n, 1)) {
            Some((root, index, inner)) => {
                let (subject, ty) = self.subject(root, &mut pre)?;
                tests.conds.push(self.node(Kind::Is { value: subject, index }, bool_ty, n));
                let held = self.payload_type(ty, index, 0).ok_or_else(|| self.not_yet(n, "a payload pattern beyond the payload"))?;
                let value = self.node(Kind::Payload { value: subject, index, field: 0 }, held, inner);
                self.pattern(inner, value, held, &mut tests)?;
                (subject, ty)
            }
            None => {
                let (subject, ty) = self.subject(t.child(n, 0), &mut pre)?;
                self.pattern(t.child(n, 1), subject, ty, &mut tests)?;
                (subject, ty)
            }
        };
        self.level(t.child(n, 0), subject, subject_ty, pre, tests, n)
    }

    /// What a pattern's tests and names come to.
    pub(super) fn level(
        &mut self,
        written: NodeId,
        subject: CoreId,
        subject_ty: TypeId,
        pre: Vec<CoreId>,
        tests: Tests,
        at: NodeId,
    ) -> Result<Level, String> {
        let moved = self.own_temporary(written, subject, subject_ty, &tests.binds, at);
        let mut lets = SmallVec::<[CoreId; 4]>::new();
        for &(local, value) in &tests.binds {
            lets.push(self.node(Kind::Let { local, value }, self.unit(), at));
        }
        if !tests.binds.is_empty() {
            lets.extend(moved);
        }
        let cond = self.all(&tests.conds, at);
        Ok(Level { pre, cond, lets })
    }

    /// Lowers the links in the order they run, declaring the names each one binds.
    pub(super) fn lower_links(&mut self, links: &Links) -> Result<Levels, String> {
        let mut levels = Levels::new();
        for &link in links {
            levels.push(match link {
                Link::Match(n) => self.match_level(n)?,
                Link::Test { node, negated } => {
                    let mut cond = self.expr(node)?;
                    if negated {
                        let ty = self.bool_ty();
                        cond = self.node(Kind::Not(cond), ty, node);
                    }
                    Level { pre: Vec::new(), cond, lets: SmallVec::new() }
                }
            });
        }
        Ok(levels)
    }

    /// `stmts` then `value`, or `value` itself where there are none.
    fn after(&mut self, stmts: &[CoreId], value: CoreId, ty: TypeId, at: NodeId) -> CoreId {
        if stmts.is_empty() {
            return value;
        }
        let (mut stmts, mut value) = (SmallVec::<[CoreId; 6]>::from_slice(stmts), Some(value));
        if ty == self.unit() {
            stmts.extend(value.take());
        }
        let stmts = self.push_items(&stmts);
        self.node(Kind::Block { stmts, value }, ty, at)
    }

    /// `success` (of the type `ty`) where every level holds, and `fail` where one does not.
    pub(super) fn chain(&mut self, mut levels: Levels, success: CoreId, fail: Option<CoreId>, ty: TypeId, at: NodeId) -> CoreId {
        let (unit, never) = (self.unit(), self.s.types.never());
        if levels.len() == 1 {
            let Some(level) = levels.pop() else { return success };
            let then = self.after(&level.lets, success, ty, at);
            let test = self.node(Kind::If { cond: level.cond, then, otherwise: fail }, ty, at);
            return self.after(&level.pre, test, ty, at);
        }
        // (several: each nests in the one before, and they share what runs where one does not hold)
        let id = LoopId(self.next_loop);
        self.next_loop += 1;
        let mut inner = if self.ty_of(success) == never {
            success
        } else if ty == unit {
            let exit = self.node(Kind::Break { to: id, value: None }, never, at);
            self.after(&[success], exit, never, at)
        } else {
            let value = self.consume_moved(success, at);
            self.node(Kind::Break { to: id, value: Some(value) }, never, at)
        };
        for level in levels.into_iter().rev() {
            let then = self.after(&level.lets, inner, unit, at);
            let test = self.node(Kind::If { cond: level.cond, then, otherwise: None }, unit, at);
            inner = self.after(&level.pre, test, unit, at);
        }
        let body = if ty == unit {
            let mut stmts = SmallVec::<[CoreId; 2]>::from_slice(&[inner]);
            stmts.extend(fail);
            let stmts = self.push_items(&stmts);
            self.node(Kind::Block { stmts, value: None }, unit, at)
        } else {
            let stmts = self.push_items(&[inner]);
            self.node(Kind::Block { stmts, value: fail }, ty, at)
        };
        self.node(Kind::Scope { id, body }, ty, at)
    }

    /// A condition that binds names, as a `bool`.
    pub(super) fn bool_chain(&mut self, links: &Links, negated: bool, at: NodeId) -> Result<CoreId, String> {
        let ty = self.bool_ty();
        let levels = self.lower_links(links)?;
        let success = self.node(Kind::Bool(!negated), ty, at);
        let fail = self.node(Kind::Bool(negated), ty, at);
        Ok(self.chain(levels, success, Some(fail), ty, at))
    }

    /// `x is p`, `x !is p`: whether it matches.
    pub(super) fn is(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let ty = self.ty(n)?;
        let level = self.match_level(n)?;
        let matched = t.kind(n) == K::Is;
        if level.lets.is_empty() {
            let test = if matched { level.cond } else { self.node(Kind::Not(level.cond), ty, n) };
            return Ok(self.after(&level.pre, test, ty, n));
        }
        let success = self.node(Kind::Bool(matched), ty, n);
        let fail = self.node(Kind::Bool(!matched), ty, n);
        Ok(self.chain(smallvec::smallvec![level], success, Some(fail), ty, n))
    }

    /// `if !level { leave }` and then the names: they are bound for the rest of the block the statement is in.
    pub(super) fn guard(&mut self, level: Level, leave: CoreId, at: NodeId) {
        let unit = self.unit();
        let holds = self.node(Kind::Unit, unit, at);
        let test = self.node(Kind::If { cond: level.cond, then: holds, otherwise: Some(leave) }, unit, at);
        self.spliced.extend(level.pre);
        self.spliced.push(test);
        self.spliced.extend(level.lets);
    }
}
