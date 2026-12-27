//! Use after move: found on the lowered form (`desugar::moves`), where every transfer of ownership is written and the
//! control flow is plain, and reported here.

use crate::{ids::TypeId, types::ty::Type};
use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::annotated_string::AnnotatedString;
use smallvec::SmallVec;

use super::{Checker, Problem};
use crate::desugar::core::DropTarget;
use crate::desugar::{MovedRead, Why};
use crate::syntax::{NodeId, NodeKind as K};
use dark_lang_common::lexer::token_buffer::TokenIndex;

impl Checker<'_> {
    pub(super) fn check_moves(&mut self) -> Result<(), SmallVec<[crate::units::Key; 4]>> {
        let found = match crate::desugar::moved_reads(self.s, self.stages, self.me, self.side, self.header) {
            Ok(found) => found,
            Err(crate::desugar::Stop::Need(keys)) => return Err(keys.into_iter().collect()),
            // (lowering it says why, where it reaches the function)
            Err(crate::desugar::Stop::Fail(_)) => return Ok(()),
        };
        for (name, read) in found {
            // (a temporary of the lowering's has no name, but a closure's parameter is named where it is read; a value the
            // bounds make `Copy` is only copied)
            let Some(name) = name.or_else(|| self.name_at(read.target, read.read)).or_else(|| self.closure_param_name(read.declared)) else {
                continue;
            };
            // (a generic type may be given one that drops: it is moved unless the bounds make it `Copy`)
            if read.why == Why::Moved && read.ty.is_valid() && !self.needs_owned_move(read.ty) && !self.is_moved_generic(read.ty) {
                continue;
            }
            if read.why == Why::Unset && self.in_unsafe(read.read) {
                continue;
            }
            let idents = self.s.stores.identifiers();
            let name = idents.get(name).to_owned();
            let at = self.tree.span(read.moved).start_index();
            match read.why {
                Why::Moved | Why::Vacant | Why::Borrows => {}
                Why::Dangling | Why::Stale => {
                    // (the syntax check follows a view a method returns, and may have said it)
                    if !self.said_at(read.read) {
                        let owner = read.owner_name.map_or("its owner".to_owned(), |n| format!("`{}`", idents.get(n)));
                        let done = if read.why == Why::Stale { "mutated" } else { "moved" };
                        let p = Problem::BadArgMode(format!("cannot use borrowed view `{name}` after {owner} was {done}"))
                            .note(at, format!("{owner} was {done} here while `{name}` still borrows it"))
                            .help(format!("finish using `{name}` before {owner} is {done}, or clone {owner} first"));
                        self.mode_error(read.read, p);
                    }
                    continue;
                }
                Why::Unset | Why::UnsetAtExit => {
                    self.unset_error(&name, &read);
                    continue;
                }
                Why::Unconsumed(_) | Why::OneBranch | Why::SkippableLoop => {
                    self.linear_error(&read);
                    continue;
                }
            }
            if read.why == Why::Moved && self.side.consuming_calls.contains(&read.read) {
                let p = Problem::BadArgMode(format!("closure `{name}` moves a captured value and can only be called once"))
                    .note(at, format!("`{name}` was called here"))
                    .help("capture a copy (`.clone()`), or make the closure again before calling it");
                self.mode_error(read.read, p);
                continue;
            }
            let p = match read.field {
                Some(field) => partial_move(&name, idents.get(field), read.whole, at),
                None => Problem::BadArgMode(format!("use of moved value `{name}`"))
                    .note(at, format!("`{name}` was moved here"))
                    .help(format!("reassign `{name}` before using it again, or {}", self.how_to_keep(read.ty))),
            };
            self.mode_error(read.read, p);
        }
        Ok(())
    }

    /// How to have a value of `ty` after a move of it: a type parameter can only be cloned where a bound says so.
    fn how_to_keep(&self, ty: TypeId) -> &'static str {
        let clone = self.s.well_known.clone_trait;
        let unbounded = ty.is_valid()
            && matches!(self.s.types.get(ty), Type::Param { .. })
            && !self.walk.facts.iter().flatten().any(|&(pred, bound)| Some(pred) == clone && bound == ty);
        if unbounded { "bound its type with `Clone` and call `.clone()` before moving" } else { "call `.clone()` before moving" }
    }

    fn linear_error(&mut self, read: &MovedRead) {
        let decl = match read.target {
            DropTarget::Param(p) => self.param_nodes.get(p as usize).copied(),
            DropTarget::Local(_) => Some(read.declared),
        };
        let Some(decl) = decl else { return };
        match read.why {
            Why::Unconsumed(reason) => {
                // (a parameter leaving where the body ends is shown at the parameter)
                let at = if matches!(read.target, DropTarget::Param(_)) && reason == "goes out of scope" {
                    decl
                } else {
                    read.read
                };
                // (a return the source does not write is a `?` or a `@caller` return, or the end of the body)
                let reason = match self.tree.kind(at) {
                    K::Return => reason,
                    // (the lowering's return for a body that ends in one is written at the body)
                    K::Block if self.tree.nodes(at).last().is_some_and(|n| self.tree.kind(n) == K::Return) => reason,
                    K::Block | K::ExprBody if reason == "is not consumed before returning" => "goes out of scope",
                    _ if reason == "is not consumed before returning" => "is not consumed before early return",
                    _ => reason,
                };
                self.report_unconsumed_linear(at, Some(decl), read.linear_field, read.ty, reason);
            }
            Why::OneBranch => {
                let moved = self.tree.span(read.moved).start_index();
                self.report_one_branch(read.read, decl, read.linear_field, read.ty, moved);
            }
            Why::SkippableLoop => {
                if let Some((ty, droppers)) = self.explicit_drop_of(read.ty) {
                    let moved = self.tree.span(read.moved).start_index();
                    self.report_skippable_loop(read.read, decl, ty, droppers, moved);
                }
            }
            Why::Moved | Why::Unset | Why::UnsetAtExit | Why::Vacant | Why::Borrows | Why::Dangling | Why::Stale => {}
        }
    }

    /// A read of what was never given a value, or a return that leaves an `out` parameter without one.
    fn unset_error(&mut self, name: &str, read: &MovedRead) {
        let tree = self.tree;
        let out = matches!(read.target, DropTarget::Param(_));
        // where it is declared: the name in the declaration
        // (of a closure's parameter, `declared` is the parameter itself)
        let closure_param = matches!(tree.kind(read.declared), K::ClosureParam | K::Param).then_some(read.declared);
        let param = match read.target {
            DropTarget::Param(p) => closure_param.or_else(|| self.param_nodes.get(p as usize).copied()),
            DropTarget::Local(_) => None,
        };
        let declared = match param {
            Some(n) if tree.kind(n) == K::ClosureParam => tree.nodes(n).next().and_then(|bind| tree.nodes(bind).nth(1)),
            Some(n) => tree.nodes(n).nth(2),
            None => tree.nodes(read.moved).nth(1),
        }
        .and_then(|n| tree.token(n));
        if read.why == Why::UnsetAtExit {
            let mut p = Problem::BadArgMode(format!("`out` parameter `{name}` must be initialized before returning"));
            if let Some(pnode) = param {
                p = p.note(tree.span(pnode).start_index(), format!("`{name}` is declared `out` here"));
            }
            let p = p.help(format!("assign `{name} = ...` or pass `&{name}` to an `out` parameter on all return paths"));
            return self.mode_error(read.read, p);
        }
        let found = format!("`{name}` is read here before it has been given a value");
        let mut p = Problem::BadArgMode(format!("cannot read uninitialized `{name}`")).found_label(crate::report::rich_text(&found));
        if let Some(at) = declared {
            let note = if out {
                format!("`{name}` is an `out` parameter: it has no value until it is assigned")
            } else {
                format!("`{name}` is declared here without a value")
            };
            p = p.note(at, note);
        }
        let p = p.help(format!(
            "give `{name}` a value before this read: initialize it where it is declared, assign `{name} = ...`, or pass `&{name}` to an `out` parameter"
        ));
        self.mode_error(read.read, p);
    }

    /// The name a parameter binds: of a closure (`|x|`), or of an inline `fn`.
    fn closure_param_name(&self, param: NodeId) -> Option<IdentifierId> {
        let t = self.tree;
        let name = match t.kind(param) {
            K::ClosureParam => t.nodes(param).next().and_then(|bind| t.nodes(bind).nth(1))?,
            K::Param => t.child(param, 2),
            _ => return None,
        };
        t.token(name).map(|at| self.tokens.get_identifier(at))
    }

    /// The name of the parameter `target`, as the read of it at `n` writes it.
    fn name_at(&self, target: DropTarget, n: NodeId) -> Option<IdentifierId> {
        let DropTarget::Param(_) = target else { return None };
        (self.tree.kind(n) == K::Name).then(|| self.tree.token(n).map(|at| self.tokens.get_identifier(at)))?
    }
}

/// A read of the moved field `field` of `name`, or (`whole`) of all of `name` after that field was moved.
fn partial_move(name: &str, field: &str, whole: bool, at: TokenIndex) -> Problem {
    let full = format!("{name}.{field}");
    let text = AnnotatedString::builder;
    let (message, found, moved, help) = if whole {
        (
            format!("use of partially moved value {name}"),
            text().identifier(name).text(" read here after field move").build(),
            text().text("field ").identifier(full.as_str()).text(" was moved here").build(),
            text().text("reassign ").identifier(full.as_str()).text(" or ").identifier(name).text(" before using ")
                .identifier(name).text(" as a whole").build(),
        )
    } else {
        (
            format!("use of moved field {full}"),
            text().text("moved field ").identifier(full.as_str()).text(" read here").build(),
            text().identifier(full.as_str()).text(" was moved here").build(),
            text().text("reassign ").identifier(full.as_str()).text(" before using it again").build(),
        )
    };
    Problem::BadArgMode(message).found_label(found).note_rich(at, moved).help_rich(help)
}
