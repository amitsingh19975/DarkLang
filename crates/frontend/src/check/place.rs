//! Whether an expression names a part of a value that something else still owns (section 26): a field or element of a
//! variable, or the place a projection gives. Such a part is read or changed where it is, never moved out, so the mode
//! checker rejects the move and lowering drops nothing it takes out of it.

use dark_lang_common::lexer::token_buffer::TokenKind;

use crate::check::side::{DerefUseMode, ModeSource, Resolution, Side};
use crate::ids::EntityId;
use crate::session::Session;
use crate::syntax::{NodeId, NodeKind as K, Tokens, Tree};
use crate::types::header::{FnHeader, Header, Mode};

pub(crate) struct Places<'a> {
    pub s: &'a Session,
    pub tree: &'a Tree,
    pub tokens: &'a Tokens,
    pub side: &'a Side,
    /// The function the expression is in.
    pub header: &'a FnHeader,
}

impl Places<'_> {
    pub(crate) fn is_part(&self, mut n: NodeId) -> bool {
        let t = self.tree;
        // whether a field or element was taken on the way down to a name
        let mut inside = false;
        loop {
            match t.kind(n) {
                K::Paren | K::WithMode | K::Ascribe => n = t.child(n, 0),
                K::Binary if t.is_coalesce(self.tokens, n) => n = t.child(n, 0),
                K::Call => {
                    let res = match self.side.res(n) {
                        Resolution::None => self.side.res(t.child(n, 0)),
                        r => r,
                    };
                    return matches!(res, Resolution::Entity(f) if self.projects(n, f) == Some(true));
                }
                K::Postfix => return self.deref_is_part(n),
                K::Index => {
                    // an `index` that returns by value makes a new one
                    if let Resolution::Entity(f) = self.side.res(n)
                        && let Some(projects) = self.projects(n, f)
                    {
                        return projects;
                    }
                    inside = true;
                    n = t.child(n, 0);
                }
                K::Member => {
                    inside = true;
                    n = t.child(n, 0);
                }
                K::Name => return inside && self.is_borrowable_variable(n),
                _ => return false,
            }
        }
    }

    /// Whether function `f`, called at `n`, returns a place in what it borrows; `None` if `f` is no function.
    /// An `@unsafe` one answers for its own result, so it never does here.
    pub(crate) fn projects(&self, n: NodeId, f: EntityId) -> Option<bool> {
        let Some(Header::Function(h)) = self.s.entities.header(f) else {
            return None;
        };
        let mode = match (h.result_mode_binder, self.side.call_mode(n)) {
            (Some(_), Some((_, ModeSource::Const(access)))) => crate::types::header::access_to_result_mode(access),
            (Some(_), _) => Mode::In,
            (None, _) => h.result_mode,
        };
        Some(!h.is_unsafe && matches!(mode, Mode::In | Mode::Inout))
    }

    /// `p.*`. A raw pointer's is unchecked, and a move out of a whole variable is the one the checker tracks.
    fn deref_is_part(&self, n: NodeId) -> bool {
        let Some(step) = self.side.deref_plan(n).and_then(|plan| plan.steps.first()) else {
            return false;
        };
        let Some(method) = step.method else {
            return false;
        };
        if matches!(self.s.entities.header(method), Some(Header::Function(h)) if h.is_unsafe) {
            return false;
        }
        if step.mode != DerefUseMode::Move {
            return true;
        }
        let Some(mut operand) = self.tree.nodes(n).next() else {
            return false;
        };
        while self.tree.kind(operand) == K::Paren {
            operand = self.tree.child(operand, 0);
        }
        self.tree.kind(operand) != K::Name
    }

    /// A local or parameter, whose parts stay its own. A `move self` method takes `self` apart.
    fn is_borrowable_variable(&self, n: NodeId) -> bool {
        match self.side.res(n) {
            Resolution::Local(_) => true,
            Resolution::Param(i) => !self
                .header
                .params
                .get(i as usize)
                .is_some_and(|p| i == 0 && p.mode == Mode::Move && p.name == self.s.common.self_),
            Resolution::Entity(_) => false,
            Resolution::None => self.tree.token(n).is_some_and(|at| {
                self.tokens.get_kind(at).is_identifier() && self.tree.local(self.tokens.get_identifier(at), n).is_some()
            }),
        }
    }
}
