//! Source locations of built ops.

use super::{Builder, Op};
use crate::parser::ir::loc::{Loc as IrLoc, LocId};

/// Where an op comes from: a file position, a name, a call chain. Cheap to copy; made by the
/// builder (`b.loc_file(..)`, `b.loc_name(..)`) and put on ops with [`Builder::with_loc`],
/// [`Builder::set_loc`] or [`OpBuilder::loc`](super::OpBuilder::loc).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Loc(pub(crate) LocId);

impl Builder {
    /// `loc("file":line:col)`
    pub fn loc_file(&mut self, file: &str, line: u32, col: u32) -> Loc {
        let file = self.module.intern_string(file);
        Loc(self.module.add_location(IrLoc::File { file, line, col }))
    }

    /// `loc("name")`
    pub fn loc_name(&mut self, name: &str) -> Loc {
        let name = self.module.intern_string(name);
        Loc(self.module.add_location(IrLoc::Name(name)))
    }

    /// Tokens `first..=last` of a front end's buffer, registered with
    /// [`SourceRegistry`](crate::parser::ir::source::SourceRegistry): what a message about the op
    /// shows, in the front end's own source.
    pub fn loc_tokens(&mut self, source: u32, first: u32, last: u32) -> Loc {
        Loc(self.module.add_location(IrLoc::Source {
            source,
            first,
            last,
        }))
    }

    /// `loc(unknown)`
    pub fn loc_unknown(&mut self) -> Loc {
        Loc(self.module.add_location(IrLoc::Unknown))
    }

    /// `loc(callsite(callee at caller))`
    pub fn loc_callsite(&mut self, callee: Loc, caller: Loc) -> Loc {
        Loc(self.module.add_location(IrLoc::Callsite {
            callee: callee.0,
            caller: caller.0,
        }))
    }

    /// `loc(fused[a, b])`
    pub fn loc_fused(&mut self, locs: &[Loc]) -> Loc {
        let locs = locs.iter().map(|l| l.0).collect();
        Loc(self.module.add_location(IrLoc::Fused {
            locs,
            metadata: None,
        }))
    }

    /// `loc(fused<"meta">[a, b])`
    pub fn loc_fused_with(&mut self, metadata: &str, locs: &[Loc]) -> Loc {
        let metadata = Some(self.module.intern_string(metadata));
        let locs = locs.iter().map(|l| l.0).collect();
        Loc(self.module.add_location(IrLoc::Fused { locs, metadata }))
    }

    /// Gives every op made from here on `loc` (or none, with `None`), until it is set again.
    pub fn set_loc(&mut self, loc: Option<Loc>) -> &mut Self {
        self.cur_loc = loc.map_or(LocId::INVALID, |l| l.0);
        self
    }

    /// The location ops are given now.
    pub fn current_loc(&self) -> Option<Loc> {
        use dark_lang_common::index::Index;
        self.cur_loc.is_valid().then_some(Loc(self.cur_loc))
    }

    /// Runs `body` with `loc` on every op it makes, then goes back to the location there was.
    pub fn with_loc<R>(&mut self, loc: Loc, body: impl FnOnce(&mut Builder) -> R) -> R {
        let saved = std::mem::replace(&mut self.cur_loc, loc.0);
        let out = body(self);
        self.cur_loc = saved;
        out
    }

    /// Says where operand `index` of an op already built is written (the variable's tokens), so a
    /// message about that use points at it and not at the whole op.
    pub fn set_operand_loc(&mut self, op: Op, index: usize, loc: Loc) {
        let op = self.module.op_mut(op.0);
        if op.operand_locs.len() <= index {
            op.operand_locs.resize(index + 1, LocId::INVALID);
        }
        op.operand_locs[index] = loc.0;
    }

    /// Gives an op already built a location.
    pub fn set_op_loc(&mut self, op: Op, loc: Loc) {
        self.module.op_mut(op.0).loc = loc.0;
    }
}
