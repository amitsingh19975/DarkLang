//! Temporaries: a new value that is only read where it is made (`mk().*`, `peek(Box.new(1))`) has no name, so the drop
//! pass would never free it. It gets a hidden local here, dropped after the smallest enclosing expression whose result
//! is a plain value (a number, a `bool`, `()`), which cannot point into it.
//!
//! Only what is certainly new is taken: freeing something that is part of another value would be far worse than the
//! leak of leaving a doubtful one.

use smallvec::SmallVec;

use super::{Desugarer, Kind, LocalId};
use crate::check::side::Resolution;
use crate::comptime::value::CtValue;
use crate::desugar::core::{CoreId, DropTarget};
use crate::ids::TypeId;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::{FnHeader, Header, Mode};
use crate::types::ty::Type;

impl Desugarer<'_> {
    /// The new values `n` reads without keeping, if its own result can hold nothing of them.
    pub(super) fn temporaries_of(&self, n: NodeId) -> SmallVec<[NodeId; 2]> {
        let mut found = SmallVec::new();
        if !matches!(self.tree.kind(n), K::Call | K::Postfix | K::Member) || !self.ty(n).is_ok_and(|ty| self.is_plain(ty)) {
            return found;
        }
        let t = self.tree;
        match t.kind(n) {
            K::Postfix if self.ident(n) == Some(self.s.common.dot_star) => {
                if let Some(operand) = t.nodes(n).next() {
                    self.root_temporary(operand, &mut found);
                }
            }
            K::Member => self.root_temporary(t.child(n, 0), &mut found),
            K::Call => self.borrowed_arguments(n, &mut found),
            _ => {}
        }
        found
    }

    /// The new value at the root of the place `n` reads (`mk().inner.*` reads `mk()`).
    fn root_temporary(&self, mut n: NodeId, found: &mut SmallVec<[NodeId; 2]>) {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren => n = t.child(n, 0),
                K::Member => n = t.child(n, 0),
                K::Postfix if self.ident(n) == Some(self.s.common.dot_star) => match t.nodes(n).next() {
                    Some(operand) => n = operand,
                    None => return,
                },
                _ => break,
            }
        }
        if t.kind(n) == K::Interp {
            // the string reads what its placeholders hold (a plain one drops its own temporaries)
            for c in t.nodes(n).filter(|&c| t.kind(c) == K::Placeholder) {
                let held = t.child(c, 0);
                if !self.ty(held).is_ok_and(|ty| self.is_plain(ty)) {
                    self.root_temporary(held, found);
                }
            }
        } else if self.is_new_value(n) {
            if self.ty(n).is_ok_and(|ty| self.needs_an_owner(ty)) {
                found.push(n);
            } else if t.kind(n) == K::Call && self.ty(n).is_ok_and(|ty| self.is_view(ty)) {
                // `mk().view()`: the view is into what the call borrowed
                self.borrowed_arguments(n, found);
            } else if matches!(t.kind(n), K::StructLit | K::ImplicitStruct) {
                // `N.{ name = mk() }`: the fields are views into what they were given
                for field in t.nodes(n).filter(|&f| matches!(t.kind(f), K::FieldInit | K::NamedArg)) {
                    let value = t.child(field, 1);
                    if self.side.view_coerce(value).is_some() {
                        self.root_temporary(value, found);
                    }
                }
            }
        } else if t.kind(n) == K::Call && self.called(n).is_some_and(|h| !gives_a_value(h)) {
            // a projection's place is in what it borrowed, which may itself be new (`first(make()).*`)
            self.borrowed_arguments(n, found);
        }
    }

    /// The arguments (and the receiver) of the call `n` that are only borrowed.
    fn borrowed_arguments(&self, n: NodeId, found: &mut SmallVec<[NodeId; 2]>) {
        let t = self.tree;
        let Some(h) = self.called(n) else { return };
        let callee = t.child(n, 0);
        let borrows = |mode: Mode| matches!(mode, Mode::Default | Mode::In);
        let mut next = 0;
        if t.kind(callee) == K::Member && h.params.first().is_some_and(|p| p.name == self.s.common.self_) {
            if borrows(h.params[0].mode) {
                self.root_temporary(t.child(callee, 0), found);
            }
            next = 1;
        }
        for a in t.nodes(n).skip(1) {
            let (param, value) = if t.kind(a) == K::NamedArg {
                let name = self.ident(t.child(a, 0));
                (h.params.iter().find(|p| Some(p.name) == name), t.child(a, 1))
            } else {
                next += 1;
                (h.params.get(next - 1), a)
            };
            if param.is_some_and(|p| borrows(p.mode)) {
                self.root_temporary(value, found);
            }
        }
    }

    /// The header of the function the call `n` names.
    fn called(&self, n: NodeId) -> Option<&FnHeader> {
        let res = match self.side.res(n) {
            Resolution::None => self.side.res(self.tree.child(n, 0)),
            r => r,
        };
        match res {
            Resolution::Entity(f) => match self.s.entities.header(f) {
                Some(Header::Function(h)) => Some(h),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether `n` certainly makes a value nothing else owns.
    pub(super) fn is_new_value(&self, n: NodeId) -> bool {
        let t = self.tree;
        let new_or_leaves = |e: NodeId| self.ty(e).is_ok_and(|ty| ty == self.s.types.never()) || self.is_new_value(e);
        match t.kind(n) {
            K::Paren | K::WithMode => self.is_new_value(t.child(n, 0)),
            K::StructLit | K::ImplicitStruct | K::MoveClosure => true,
            K::Closure => {
                // Only lift a `{ [captures] ... }` literal to a droppable temp when it explicitly owns captures.
                let cap_list = t.child(n, 0);
                t.kind(cap_list) != K::None
                    && t.nodes(cap_list).any(|item| {
                        t.kind(item) == K::CaptureItem && {
                            let (mode_node, _, init_node) = t.children3(item);
                            t.kind(init_node) != K::None
                                || t.token(mode_node)
                                    .is_some_and(|tok| self.tokens.get_token_text(tok) == "move")
                        }
                    })
            }
            // a function that gives a place (`-> in T`) gives part of what it borrowed
            K::Call => {
                if self
                    .closure_state
                    .as_ref()
                    .is_some_and(|cs| cs.bubbled_clones.iter().any(|&(c, _, _)| c == n))
                {
                    return false;
                }
                match self.called(n) {
                    Some(h) => gives_a_value(h),
                    // `.some(x)`: a variant takes what it is given, so it is new when its payload was new or is moved in
                    None => t.kind(t.child(n, 0)) == K::ImplicitMember && t.nodes(n).skip(1).all(|a| self.is_taken(a)),
                }
            }
            K::Block => t.nodes(n).last().is_some_and(new_or_leaves),
            K::Binary if t.is_coalesce(self.tokens, n) => {
                self.is_new_value(t.child(n, 0)) && new_or_leaves(t.child(n, 1))
            }
            _ => match t.builtin_form(n) {
                Some(BuiltinForm::If) => {
                    let parts: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                    parts.len() == 4
                        && t.kind(parts[3]) != K::None
                        && new_or_leaves(parts[1])
                        && new_or_leaves(parts[3])
                        && t.nodes(parts[2]).all(|arm| t.nodes(arm).nth(1).is_some_and(new_or_leaves))
                }
                Some(BuiltinForm::Match) => t
                    .nodes(n)
                    .nth(1)
                    .is_some_and(|arms| t.nodes(arms).all(|arm| t.nodes(arm).last().is_some_and(new_or_leaves))),
                _ => false,
            },
        }
    }

    /// Whether `n` reads a value that is someone's already: a name, a field, an element, `p.*`, or a call that gives
    /// a place.
    pub(super) fn reads_a_place(&self, n: NodeId) -> bool {
        let t = self.tree;
        match t.kind(n) {
            K::Paren | K::WithMode => self.reads_a_place(t.child(n, 0)),
            K::Name | K::Member | K::Index => true,
            K::Postfix => self.ident(n) == Some(self.s.common.dot_star),
            K::Call => {
                self.closure_state
                    .as_ref()
                    .is_some_and(|cs| cs.bubbled_clones.iter().any(|&(c, _, _)| c == n))
                    || self.called(n).is_some_and(|h| !gives_a_value(h))
            }
            _ => false,
        }
    }

    /// Whether the value `a` given to a variant is the variant's alone: a new one, a local or a `move` parameter (which
    /// this moves), or nothing that is ever freed. A field, an element or a borrowed parameter is still its owner's.
    fn is_taken(&self, a: NodeId) -> bool {
        if self.ty(a).is_ok_and(|ty| !self.needs_an_owner(ty)) || self.is_new_value(a) {
            return true;
        }
        match self.side.res(a) {
            Resolution::Local(_) => self.tree.kind(a) == K::Name,
            Resolution::Param(i) => {
                self.tree.kind(a) == K::Name && self.h.params.get(i as usize).is_some_and(|p| p.mode == Mode::Move)
            }
            _ => false,
        }
    }

    /// A result that can point at nothing.
    fn is_plain(&self, ty: TypeId) -> bool {
        matches!(
            self.s.types.get(ty),
            Type::Int { .. } | Type::Index { .. } | Type::Float { .. } | Type::Within { .. } | Type::Mask { .. } | Type::Unit
        )
    }

    /// `str` or a slice.
    fn is_view(&self, ty: TypeId) -> bool {
        let wk = &self.s.well_known;
        let is_str = wk.default_string.is_some_and(|e| {
            matches!(self.s.entities.header(e), Some(Header::Constant(CtValue::Type(t))) if *t == ty)
        });
        is_str || matches!(self.s.types.get(ty), Type::Nominal { entity, .. } if Some(*entity) == wk.slice)
    }

    /// A type that is dropped by itself (one that must be dropped by hand is the checker's to report).
    fn needs_an_owner(&self, ty: TypeId) -> bool {
        !self.is_primitive_no_drop(ty)
            && !matches!(crate::types::layout::explicit_drop_info_of_ty(self.s, self.stages, ty), Ok(Some(_)))
    }

    /// Lowers `n`, which reads the temporaries `temps`: each is kept in a local where it is made, and dropped once `n`
    /// has its result.
    pub(super) fn with_temporaries(&mut self, n: NodeId, temps: &[NodeId]) -> Result<CoreId, String> {
        let mut locals = SmallVec::<[(LocalId, TypeId); 2]>::new();
        for &temp in temps {
            let ty = self.ty(temp)?;
            let local = self.hidden(temp, ty, false);
            locals.push((local, ty));
            self.temporaries.push((temp, local));
        }
        let before = self.reading.replace(n);
        let value = self.expr(n);
        self.reading = before;
        let value = value?;
        let ty = self.ty(n)?;
        let unit = self.unit();
        let mut stmts = SmallVec::<[CoreId; 4]>::new();
        let result = if ty == unit {
            stmts.push(value);
            None
        } else {
            let out = self.hidden(n, ty, false);
            stmts.push(self.node(Kind::Let { local: out, value }, unit, n));
            Some(self.node(Kind::Local(out), ty, n))
        };
        for &(local, held) in locals.iter().rev() {
            // (one that owns nothing was not kept)
            if !is_kept(&self.nodes, local) {
                continue;
            }
            stmts.push(self.node(Kind::Drop { target: DropTarget::Local(local), ty: held }, unit, n));
        }
        let stmts = self.push_items(&stmts);
        Ok(self.node(Kind::Block { stmts, value: result }, ty, n))
    }

    /// The temporary `n` itself: made here, into the local its reader drops.
    pub(super) fn keep_temporary(&mut self, n: NodeId, local: LocalId) -> Result<CoreId, String> {
        let value = self.expr(n)?;
        // a closure that owns nothing is passed as it is: there is nothing to drop, and what reads it may need to see the
        // closure itself (`gpu.launch`)
        if super::drops::owns_nothing(self.s, &self.nodes, &self.closures, value) {
            return Ok(value);
        }
        let ty = self.ty(n)?;
        let unit = self.unit();
        let made = self.node(Kind::Let { local, value }, unit, n);
        let stmts = self.push_items(&[made]);
        let read = self.node(Kind::Local(local), ty, n);
        Ok(self.node(Kind::Block { stmts, value: Some(read) }, ty, n))
    }
}

/// Whether the temporary `local` was made into its local, and so has to be dropped.
fn is_kept(nodes: &[super::core::Node], local: LocalId) -> bool {
    nodes.iter().any(|node| matches!(node.kind, Kind::Let { local: l, .. } if l == local))
}

/// Whether the function gives a value of its own, and not a place in what it borrowed. An `@unsafe` one may give a
/// copy of a value that something still owns (`p.read()`), so its result is never taken to be new.
fn gives_a_value(h: &FnHeader) -> bool {
    !h.is_unsafe && h.result_mode_binder.is_none() && !matches!(h.result_mode, Mode::In | Mode::Inout)
}
