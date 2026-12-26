//! Use after move: found on the lowered form (`desugar::moves`), where every transfer of ownership is written and the
//! control flow is plain, and reported here.

use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::annotated_string::AnnotatedString;
use smallvec::SmallVec;

use super::{Checker, Problem};
use crate::desugar::core::DropTarget;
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
            let Some(name) = name.or_else(|| self.name_at(read.target, read.read)) else { continue };
            if read.ty.is_valid() && !self.needs_owned_move(read.ty) {
                continue;
            }
            let idents = self.s.stores.identifiers();
            let name = idents.get(name).to_owned();
            let at = self.tree.span(read.moved).start_index();
            let p = match read.field {
                Some(field) => partial_move(&name, idents.get(field), read.whole, at),
                None => Problem::BadArgMode(format!("use of moved value `{name}`"))
                    .note(at, format!("`{name}` was moved here"))
                    .help(format!("reassign `{name}` before using it again, or call `.clone()` before moving")),
            };
            self.mode_error(read.read, p);
        }
        Ok(())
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
