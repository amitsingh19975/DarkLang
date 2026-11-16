//! Linking a file into a module: the program names what it uses (`@lib::@inc`), and only the items that are reached are read.

use std::collections::VecDeque;

use ahash::AHashSet;
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};

use super::{DilmError, DilmFile, Payload, SourceRange, encode};
use crate::parser::ir::{
    context::Context,
    flags::OpFlags,
    ids::OpId,
    loc::{Loc, LocId, TokenSpanIndex},
    module::Module,
    op::{Block, Op, Region, RegionKind},
};

/// Which items of the file are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Roots {
    /// The ones the module refers to as `@alias::@name`, and the ones those refer to, and so on.
    Referenced,
    /// Every item.
    All,
}

/// What a link did.
#[derive(Debug, Clone)]
pub struct LinkReport {
    /// The nested module the items went into.
    pub module: OpId,
    /// The names of the items that were read, in the order they were.
    pub loaded: Vec<String>,
}

impl Module {
    /// Makes `module @alias { … }` out of the items of `file` that the module reaches (see [`Roots`]). The items are made in this module (its ids, its value
    /// store), so nothing is rewritten, and after this a pass sees a nested module like any other.
    ///
    /// The file must hold our IR (`Payload::Ir`), and be of a layout this compiler reads.
    pub fn link_dilm(&mut self, ctx: &Context, file: &DilmFile, alias: &str, roots: Roots) -> Result<LinkReport, DilmError> {
        file.check_dialects(ctx, self)?;
        let ident = self.intern_ident(alias);
        if self.symbols.lookup(self.root, ident).is_some_and(|op| self.ops.get(op).is_some()) {
            return Err(DilmError::Duplicate(alias.to_owned()));
        }

        // what is wanted: the names the module refers to inside the alias
        let mut want: VecDeque<String> = VecDeque::new();
        match roots {
            Roots::All => want.extend(file.items().iter().map(|i| i.name.clone())),
            Roots::Referenced => {
                let mut refs = Vec::new();
                for (_, op) in self.ops.iter() {
                    encode::collect_refs(ctx, self, op.attrs, &mut refs);
                }
                want.extend(names_inside(&refs, alias));
            }
        }

        let nested = self.new_nested_module(ctx, alias, ident);
        let block = {
            let region = self.ops[nested].regions[0];
            self.regions[region].blocks[0]
        };
        let mut loaded: Vec<String> = Vec::new();
        let mut seen: AHashSet<String> = AHashSet::new();
        while let Some(name) = want.pop_front() {
            if !seen.insert(name.clone()) {
                continue;
            }
            // a name nothing in the file defines is for the checks to report
            let Some(item) = file.item(&name) else { continue };
            if item.payload != Payload::Ir {
                // (nothing of this link stays)
                self.unlink_nested(nested, &loaded);
                return Err(DilmError::WrongPayload { found: item.payload });
            }
            let loc = self.location_of(ctx, item.source.as_ref());
            let root = match self.load_item(ctx, file.item_bytes(item), block, loc) {
                Ok(root) => root,
                Err(error) => {
                    // nothing of this link stays
                    self.unlink_nested(nested, &loaded);
                    return Err(error);
                }
            };
            self.define_symbols(root);
            loaded.push(name);
            want.extend(item.deps.iter().cloned());
            let mut refs = Vec::new();
            for &op in &encode::Shape::of(self, root).ops {
                encode::collect_refs(ctx, self, self.ops[op].attrs, &mut refs);
            }
            want.extend(names_inside(&refs, alias));
        }
        Ok(LinkReport { module: nested, loaded })
    }

    /// An empty `module @alias { }` at the end of the top level.
    fn new_nested_module(&mut self, ctx: &Context, alias: &str, ident: dark_lang_common::value_store::IdentifierId) -> OpId {
        let name = self.intern_string("builtin.module");
        let mut op = Op::new(name);
        op.flags |= OpFlags::ISOLATED_FROM_ABOVE | OpFlags::SYMBOL_TABLE | OpFlags::SYMBOL;
        let id = self.ops.insert(op);
        let region = self.regions.insert(Region {
            blocks: Default::default(),
            kind: RegionKind::Graph,
            parent: id,
            params: vec![],
            ret_span: TokenSpanIndex::INVALID,
        });
        let label = self.intern_ident("<module>");
        let block = self.blocks.insert(Block {
            label,
            label_span: TokenSpanIndex::INVALID,
            args: Default::default(),
            head: OpId::INVALID,
            tail: OpId::INVALID,
            preds: vec![],
            attrs: crate::parser::ir::ids::AttrId::INVALID,
            parent: region,
        });
        self.regions[region].blocks.push(block);
        self.ops[id].regions.push(region);
        self.name_symbol(ctx, id, alias, ident);
        self.append_op(self.module_block(), id);
        self.symbols.define(self.root, ident, id, TokenIndex::INVALID);
        id
    }

    /// A location for the ops of an item: the stretch of the source it was written in, when the file says.
    fn location_of(&mut self, _ctx: &Context, source: Option<&SourceRange>) -> LocId {
        let Some(s) = source else { return LocId::INVALID };
        let file = self.intern_string(&s.file);
        self.add_location(Loc::FileRange { file, line: s.line, col: s.col, end_line: s.end_line, end_col: s.end_col })
    }

    /// Defines, in the table each is in, every symbol of the item that `root` defines.
    fn define_symbols(&mut self, root: OpId) {
        let mut stack = vec![root];
        while let Some(op) = stack.pop() {
            let name = self.ops[op].sym_name;
            if name.is_valid() {
                if let Some(table) = self.enclosing_table(self.ops[op].parent) {
                    self.symbols.define(table, name, op, TokenIndex::INVALID);
                }
            }
            let regions: Vec<_> = self.ops[op].regions.iter().copied().collect();
            for region in regions {
                for block in self.regions[region].blocks.clone() {
                    stack.extend(self.block_ops(block).collect::<Vec<_>>());
                }
            }
        }
    }

    /// Takes back a nested module made by a link that failed, and what had been read into it.
    fn unlink_nested(&mut self, nested: OpId, _loaded: &[String]) {
        let name = self.ops[nested].sym_name;
        self.remove_op(nested);
        self.symbols.forget(nested, Some(self.root), name);
    }
}

/// The second segment of every reference whose first is `alias` (`@alias::@name` is `name`).
fn names_inside(refs: &[Vec<String>], alias: &str) -> Vec<String> {
    refs.iter().filter(|p| p.len() >= 2 && p[0] == alias).map(|p| p[1].clone()).collect()
}
