//! Linking a file into a module: the program names what it uses (`@lib::@inc`), and only the items that are reached are read.

use std::collections::VecDeque;

use ahash::AHashSet;
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};

use super::{DilmError, DilmFile, Payload, SourceRange, decode, encode, upgrade};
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

/// Which items come with their body, the others as a declaration (see `Item::interface`).
///
/// A generic function always needs its body (the importer makes the instances), and so does a function marked `inline` unless `None` is asked for. An item whose
/// payload is MLIR has no IR body: it comes as a declaration, whatever is asked, and the JIT supplies the code. With `None`, a generic function that the file
/// also holds as MLIR (a [`GEN_ARTIFACT`]) comes as a declaration too: MLIR makes its instances from that (`dilm::link_generics` in the MLIR crate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bodies {
    /// Every item that has IR as its body, as a definition.
    All,
    /// The bodies of generic functions and of functions marked `inline`; the rest are declarations.
    GenericsOnly,
    /// Only generic functions keep their body, and only the ones the file has no MLIR form of (a declaration of those could not be instantiated); every other
    /// function is a declaration.
    None,
}

/// The kind of the artifact that holds a generic function as MLIR, the `gen` dialect's, written by the MLIR crate: one per item, with an empty key.
pub const GEN_ARTIFACT: &str = "gen";

/// What a link did.
#[derive(Debug, Clone)]
pub struct LinkReport {
    /// The nested module the items went into.
    pub module: OpId,
    /// The names of the items that were read, in the order they were.
    pub loaded: Vec<String>,
    /// The names of the items that came as a declaration (a subset of `loaded`).
    pub declarations: Vec<String>,
}

/// What a link has done so far.
struct State<'a> {
    file: &'a DilmFile,
    alias: &'a str,
    nested: OpId,
    block: crate::parser::ir::ids::BlockId,
    bodies: Bodies,
    upgrades: upgrade::Plan,
    loaded: Vec<String>,
    declarations: Vec<String>,
    /// The items being read (an item that needs one of them is a cycle).
    active: Vec<String>,
    done: AHashSet<String>,
}

impl Module {
    /// Makes `module @alias { … }` out of the items of `file` that the module reaches (see [`Roots`]). The items are made in this module (its ids, its value
    /// store), so nothing is rewritten, and after this a pass sees a nested module like any other.
    ///
    /// The file must hold our IR (`Payload::Ir`), and be of a layout this compiler reads.
    pub fn link_dilm(&mut self, ctx: &Context, file: &DilmFile, alias: &str, roots: Roots) -> Result<LinkReport, DilmError> {
        self.link_dilm_with(ctx, file, alias, roots, Bodies::All)
    }

    /// [`Self::link_dilm`] with the choice of which items come with their body (see [`Bodies`]).
    pub fn link_dilm_with(&mut self, ctx: &Context, file: &DilmFile, alias: &str, roots: Roots, bodies: Bodies) -> Result<LinkReport, DilmError> {
        file.check_dialects(ctx, self)?;
        let upgrades = upgrade::Plan::new(ctx, self, file)?;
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
                for (id, op) in self.ops.iter() {
                    encode::collect_refs(ctx, self, op.attrs, &mut refs);
                    // (what a dialect keeps outside the attributes: the symbols of an assembly instruction)
                    for path in crate::parser::ir::symbols::dialect_refs(self, ctx, id) {
                        refs.push(path.iter().map(|&s| self.get_ident(s).to_owned()).collect());
                    }
                }
                want.extend(names_inside(&refs, alias));
            }
        }

        let nested = self.new_nested_module(ctx, alias, ident);
        let block = {
            let region = self.ops[nested].regions[0];
            self.regions[region].blocks[0]
        };
        let mut state = State { file, alias, nested, block, bodies, upgrades, loaded: Vec::new(), declarations: Vec::new(), active: Vec::new(), done: AHashSet::new() };
        let mut seen: AHashSet<String> = AHashSet::new();
        while let Some(name) = want.pop_front() {
            if !seen.insert(name.clone()) {
                continue;
            }
            if let Err(error) = self.link_item(ctx, &mut state, &name, &mut want) {
                // nothing of this link stays
                self.unlink_nested(nested, &state.loaded);
                return Err(error);
            }
        }
        Ok(LinkReport { module: nested, loaded: state.loaded, declarations: state.declarations })
    }

    /// Loads every item of a standalone `.dilm` file directly into this module's top-level block,
    /// preserving original symbol names (used to load cached build-runner modules into the VM).
    pub fn load_dilm(&mut self, ctx: &Context, file: &DilmFile) -> Result<LinkReport, DilmError> {
        file.check_dialects(ctx, self)?;
        let upgrades = upgrade::Plan::new(ctx, self, file)?;
        let root = self.root;
        let region = self.ops[root].regions[0];
        let block = self.regions[region].blocks[0];
        let mut state = State {
            file,
            alias: "",
            nested: root,
            block,
            bodies: Bodies::All,
            upgrades,
            loaded: Vec::new(),
            declarations: Vec::new(),
            active: Vec::new(),
            done: AHashSet::new(),
        };
        let mut want: VecDeque<String> = file.items().iter().map(|i| i.name.clone()).collect();
        let mut seen: AHashSet<String> = AHashSet::new();
        while let Some(name) = want.pop_front() {
            if !seen.insert(name.clone()) {
                continue;
            }
            self.link_item(ctx, &mut state, &name, &mut want)?;
        }
        Ok(LinkReport { module: root, loaded: state.loaded, declarations: state.declarations })
    }

    /// Reads one item, after the items its types name, and queues the ones it refers to.
    fn link_item(&mut self, ctx: &Context, st: &mut State, name: &str, want: &mut VecDeque<String>) -> Result<(), DilmError> {
        if st.done.contains(name) {
            return Ok(());
        }
        // a name nothing in the file defines is for the checks to report
        let file = st.file;
        let Some(item) = file.item(name) else { return Ok(()) };
        // the body, or the declaration
        let declaration = match (&item.interface, item.payload) {
            (Some(_), Payload::Mlir) => true,
            (None, Payload::Mlir) => return Err(DilmError::WrongPayload { found: item.payload }),
            (Some(_), Payload::Ir) => match st.bodies {
                Bodies::All => false,
                Bodies::GenericsOnly => !item.inline && !item.generic,
                Bodies::None => !item.generic || item.artifacts.iter().any(|a| a.kind == GEN_ARTIFACT),
            },
            (None, Payload::Ir) => false,
        };
        let (bytes, needs, deps) = match (&item.interface, declaration) {
            (Some(interface), true) => (file.interface_bytes(interface), &interface.needs, &interface.deps),
            _ => (file.item_bytes(item), &item.needs, &item.deps),
        };
        // what its types name is defined before it
        if st.active.iter().any(|n| n == name) {
            return Err(DilmError::Unsupported(format!("`{name}` and the items it names are defined in terms of each other")));
        }
        st.active.push(name.to_owned());
        for need in needs {
            if st.active.iter().any(|n| n == need) {
                return Err(DilmError::Unsupported(format!("types of the items `{need}` and `{name}` are defined in terms of each other")));
            }
            self.link_item(ctx, st, need, want)?;
        }
        st.active.pop();

        let loc = self.location_of(ctx, item.source.as_ref());
        let op_locs: Vec<(u32, LocId)> = file.source_map(item)?.iter().map(|(n, range)| (*n, self.location_of(ctx, Some(range)))).collect();
        let cx = decode::LoadCx { loc, op_locs: &op_locs, scope: st.nested, upgrades: &st.upgrades };
        let root = self.load_item(ctx, bytes, st.block, &cx)?;
        self.define_symbols(root);
        st.done.insert(name.to_owned());
        st.loaded.push(name.to_owned());
        if declaration {
            st.declarations.push(name.to_owned());
        }
        want.extend(deps.iter().cloned());
        let mut refs = Vec::new();
        for &op in &encode::Shape::of(self, root).ops {
            encode::collect_refs(ctx, self, self.ops[op].attrs, &mut refs);
        }
        want.extend(names_inside(&refs, st.alias));
        Ok(())
    }

    /// An empty `module @alias { }` at the end of the top level.
    fn new_nested_module(&mut self, ctx: &Context, alias: &str, ident: dark_lang_common::value_store::IdentifierId) -> OpId {
        let name = self.intern_string("builtin.module");
        let mut op = Op::new(name);
        op.op_id = crate::parser::ir::dialect::op_id::BuiltinOp::MODULE;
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

/// `ALIAS=PATH`, as the command line gives it: the file at `path` becomes `module ALIAS` of `module`. A `.dilm` file is linked (only what the program reaches is
/// read); anything else is a `.dil` source, lexed with the context's store and absorbed.
pub fn import_module(ctx: &std::sync::Arc<Context>, module: &mut Module, import: &str) -> Result<(), String> {
    use super::DilmFile;
    let (alias, path) = import.split_once('=').ok_or("write it as ALIAS=PATH")?;
    if alias.is_empty() {
        return Err("the alias is empty".to_owned());
    }
    if path.ends_with(".dilm") {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let file = DilmFile::open(bytes).map_err(|e| format!("{path}: {e}"))?;
        module.link_dilm_with(ctx, &file, alias, Roots::Referenced, Bodies::All).map(|_| ()).map_err(|e| format!("{path}: {e}"))
    } else {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let other = crate::vm::parse_module(ctx, &text, path)?;
        module.absorb_module(ctx, other, alias).map(|_| ()).map_err(|e| format!("{path}: {e}"))
    }
}
