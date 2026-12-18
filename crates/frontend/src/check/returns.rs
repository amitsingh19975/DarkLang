//! Whether a function with a result can reach the end of its body without giving one.

use dark_lang_common::index::Index;

use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K};
use crate::units::entity::{EntityKind, Flavour};

use super::side::{ExpandedCode, Side};
use super::{Checker, Problem};

impl Checker<'_> {
    /// Reports a block body that can run off its end though the function gives a value. Run once a body is checked
    /// with no error: a diverging expression is typed `never` by then. (A trailing expression is no result: only
    /// `return`, or a `= expression` body, gives one.)
    pub(super) fn check_missing_return(&mut self) {
        let entity = *self.s.entities.get(self.me);
        let plain = match entity.kind {
            EntityKind::Function(f) => matches!(f, Flavour::Plain | Flavour::Gpu),
            EntityKind::Instance => self
                .s
                .entities
                .instance_of(self.me)
                .is_some_and(|of| matches!(self.s.entities.get(of.f).kind, EntityKind::Function(Flavour::Plain | Flavour::Gpu))),
            _ => false,
        };
        if !plain || self.s.entities.is_computed(self.me) {
            return;
        }
        // the walk of the whole body, in the function's own file: not one of an expanded `#for` body or quote
        if self.walk.file != entity.file {
            return;
        }
        let t = self.tree;
        let Some(func) = t.nodes(entity.node).nth(3).filter(|&f| t.kind(f) == K::Fn) else { return };
        let Some(body) = t.nodes(func).nth(4) else { return };
        if t.kind(body) != K::Block || !(self.walk.start..=self.walk.end).contains(&body.index()) {
            return;
        }
        let result = self.result();
        if result == self.unit()
            || result == self.s.types.error()
            || self.is_open(result)
            || (self.generator_yield_ty().is_some() && body_has_yield(t, body))
        {
            return;
        }
        if self.completes(self.side, body) {
            let at = t.nodes(body).last().unwrap_or(body);
            let name = self.ty_name(result);
            self.report(at, Problem::MissingReturn(name));
        }
    }

    /// Whether control can go on past `n`. What can't be told from here (inline IR, code a macro wrote, a compile-time
    /// choice an instance makes) counts as not going on, so nothing is reported on a guess.
    pub(super) fn completes(&self, side: &Side, n: NodeId) -> bool {
        let t = self.tree;
        if side.ty(n) == Some(self.never()) {
            return false;
        }
        if let Some(expansion) = side.expansion(n) {
            return match expansion {
                // the arm a `#match` chose, or each turn of a `#for`, one after the other
                ExpandedCode::Unrolled(arms) => arms.iter().all(|arm| self.completes(&arm.side, arm.body)),
                ExpandedCode::Empty => true,
                _ => false,
            };
        }
        match t.kind(n) {
            K::Return | K::Break | K::Continue => false,
            K::Block => t.nodes(n).all(|c| self.completes(side, c)),
            // (`return x;` is its `return`, dropped)
            K::Unsafe | K::Scoped | K::Discard => t.nodes(n).filter(|&c| t.kind(c) != K::Attrs).all(|c| self.completes(side, c)),
            // its `else` block leaves; the statement goes on when the value matches
            K::LetElse => self.completes(side, t.child(n, 1)),
            K::ConstElse => false,
            _ => match t.builtin_form(n) {
                Some(BuiltinForm::If | BuiltinForm::CtIf) => self.if_completes(side, n),
                Some(BuiltinForm::Match) => {
                    let branches = self.branch_bodies(n);
                    branches.is_empty() || branches.iter().any(|&b| self.completes(side, b))
                }
                // `while true` ends only by a `break` out of it
                Some(BuiltinForm::While) => {
                    self.text(t.child(n, 0)) != "true" || self.walk.breaks.get(&n).is_some_and(|b| !b.is_empty())
                }
                Some(BuiltinForm::CtMatch | BuiltinForm::CtFor | BuiltinForm::IrSnippet) => false,
                _ => true,
            },
        }
    }

    /// `completes` of an `if` or `#if`: through the arms its known conditions leave.
    fn if_completes(&self, side: &Side, n: NodeId) -> bool {
        let t = self.tree;
        let compile_time = t.builtin_form(n) == Some(BuiltinForm::CtIf);
        let captures: smallvec::SmallVec<[NodeId; 4]> = t.nodes(n).collect();
        let (Some(&cond), Some(&then)) = (captures.first(), captures.get(1)) else {
            return true;
        };
        let mut arms: smallvec::SmallVec<[(NodeId, NodeId); 4]> = smallvec::smallvec![(cond, then)];
        if let Some(&else_ifs) = captures.get(2) {
            for arm in t.nodes(else_ifs) {
                arms.push((t.child(arm, 0), t.child(arm, 1)));
            }
        }
        let mut any = false;
        for (cond, body) in arms {
            match side.known(cond) {
                Some(true) => return any || self.completes(side, body),
                Some(false) => {}
                // a `#if` no instance has chosen yet: what is in it isn't checked, so nothing is said of it
                None if compile_time => return false,
                None => any |= self.completes(side, body),
            }
        }
        let otherwise = captures.get(3).copied();
        any || otherwise.is_none_or(|o| t.kind(o) == K::None || self.completes(side, o))
    }
}

/// Returns `true` if `root` contains a `K::Yield` not nested inside a child `K::Fn`/`K::Closure`.
pub(super) fn body_has_yield(t: &crate::syntax::Tree, root: NodeId) -> bool {
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        match t.kind(n) {
            K::Yield => return true,
            K::Fn | K::Closure | K::MoveClosure => {}
            _ => {
                for c in t.nodes(n) {
                    stack.push(c);
                }
            }
        }
    }
    false
}
