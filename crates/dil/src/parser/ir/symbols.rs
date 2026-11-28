//! Symbols: ops that define a name (`func.func @f`, `module @m`, anything with a `sym_name`
//! attribute) and the references to them (`@f`, `@outer::@inner`).
//!
//! A symbol lives in the nearest enclosing *symbol table* op (flag `SYMBOL_TABLE`; the module
//! root is one). `@a` is looked up in the nearest table only, not in outer ones, and
//! `@a::@b` continues inside the symbol table `@a` names. References do not have to follow
//! definitions.
//!
//! Resolution is a separate step from conversion because it needs every definition first. The
//! pure logic is here; the converter feeds it positions and reports the errors.

use std::collections::HashMap;

use dark_lang_common::{lexer::token_buffer::TokenIndex, value_store::IdentifierId};
use smallvec::SmallVec;

use super::{
    context::Context,
    flags::OpFlags,
    ids::{BlockId, OpId},
    loc::TokenSpanIndex,
    module::Module,
};

/// Where a dialect says what the ops it owns refer to. Symbol references in attributes are found by
/// the analysis itself; a dialect that keeps references somewhere else (in the payload of its ops,
/// in a side table) implements this and returns itself from `IrDialect::as_symbol_refs`.
pub trait SymbolRefs: Send + Sync {
    /// Reports every symbol `op` refers to, through `sink`. Called once per op of the dialect.
    fn collect(&self, module: &Module, ctx: &Context, op: OpId, sink: &mut dyn RefSink);

    /// Names again the symbols `op` refers to: `rename` gets each path as it is written and says the one name it is to be (`None` leaves it). A pass that
    /// renames or moves symbols (`flatten-symbols`) calls it for the references that are not in an attribute. The default changes nothing.
    fn rewrite(&self, _module: &mut Module, _ctx: &Context, _op: OpId, _rename: &mut dyn FnMut(&[IdentifierId]) -> Option<IdentifierId>) {}
}

/// The paths of the symbol references an op keeps outside its attributes, as its dialect says (see [`SymbolRefs`]).
pub fn dialect_refs(module: &Module, ctx: &Context, op: OpId) -> Vec<Vec<IdentifierId>> {
    struct Paths(Vec<Vec<IdentifierId>>);
    impl RefSink for Paths {
        fn path(&mut self, path: &[IdentifierId], _at: TokenSpanIndex) {
            self.0.push(path.to_vec());
        }

        fn type_def(&mut self, _def: OpId) {}
    }
    let Some(dialect) = module.resolve_dialect(ctx, module.op(op).dialect) else {
        return Vec::new();
    };
    let Some(refs) = dialect.as_symbol_refs() else {
        return Vec::new();
    };
    let mut paths = Paths(Vec::new());
    refs.collect(module, ctx, op, &mut paths);
    paths.0
}

/// What a dialect reports references to.
pub trait RefSink {
    /// `op` refers to the symbol at `path` (`@a::@b` is `[a, b]`), looked up from where `op` is.
    /// `at` is where it is written, or invalid.
    fn path(&mut self, path: &[IdentifierId], at: TokenSpanIndex);

    /// `op` applies the `type.def` `def` in a type of its own.
    fn type_def(&mut self, def: OpId);
}

/// An op that defines a symbol.
#[derive(Debug, Clone, Copy)]
pub struct SymbolDef {
    /// The block holding the defining op: the table is the nearest symbol-table ancestor of it.
    pub block: BlockId,
    pub name: IdentifierId,
    pub op: OpId,
    /// Where it is defined, for "first defined here".
    pub at: TokenIndex,
}

/// A reference `@a::@b::@c` made from inside `block`.
#[derive(Debug, Clone)]
pub struct SymbolUse {
    pub block: BlockId,
    /// The op that makes the reference, when known (the converter does not record it; the symbol
    /// analysis does), so a finding about it can point at the op.
    pub op: OpId,
    pub path: SmallVec<[IdentifierId; 2]>,
    pub at: TokenIndex,
    /// The last token of each segment, so a diagnostic can mark `@a::@b` up to the segment
    /// that failed.
    pub ends: SmallVec<[TokenIndex; 2]>,
}

#[derive(Debug, Clone)]
pub enum SymbolError {
    /// `second` defines a name that `first` already defines in the same table.
    Duplicate {
        name: IdentifierId,
        first: TokenIndex,
        second: TokenIndex,
        /// The op that defines the name the second time.
        op: OpId,
    },
    /// Segment `segment` of the path names nothing. `table` is the table that was searched.
    Unresolved {
        use_: SymbolUse,
        segment: usize,
        table: Option<OpId>,
    },
}

/// Fewer definitions or references than this are handled on the calling thread.
const PAR_MIN: usize = 16 * 1024;

/// The symbol tables of a module and what each reference resolved to.
#[derive(Debug, Default, Clone)]
pub struct SymbolTables {
    tables: HashMap<OpId, HashMap<IdentifierId, (OpId, TokenIndex)>>,
    resolved: Vec<(SymbolUse, Option<OpId>)>,
}

impl SymbolTables {
    /// Builds the tables from the definitions. A repeated name keeps its first definition.
    ///
    /// With `par`, the table each definition belongs to is found on several threads (it walks
    /// up the module), and the tables are then filled in definition order, so the result is the
    /// same.
    pub fn build(module: &Module, defs: &[SymbolDef], par: bool) -> (Self, Vec<SymbolError>) {
        let mut tables: HashMap<OpId, HashMap<IdentifierId, (OpId, TokenIndex)>> = HashMap::new();
        let mut errors = Vec::new();
        let owners: Vec<Option<OpId>> = if par && defs.len() >= PAR_MIN {
            use rayon::prelude::*;
            defs.par_iter()
                .map(|d| module.enclosing_table(d.block))
                .collect()
        } else {
            defs.iter()
                .map(|d| module.enclosing_table(d.block))
                .collect()
        };
        for (def, table) in defs.iter().zip(owners) {
            let Some(table) = table else {
                continue;
            };
            let names = tables.entry(table).or_default();
            match names.get(&def.name) {
                Some(&(_, first)) => errors.push(SymbolError::Duplicate {
                    name: def.name,
                    first,
                    second: def.at,
                    op: def.op,
                }),
                None => {
                    names.insert(def.name, (def.op, def.at));
                }
            }
        }
        (
            Self {
                tables,
                resolved: Vec::new(),
            },
            errors,
        )
    }

    /// Forgets the definition `op` (and the table it owns, if it is one): it was erased.
    /// `table` and `name` are where it was defined; passing them keeps this O(1).
    pub fn forget(&mut self, op: OpId, table: Option<OpId>, name: IdentifierId) {
        self.tables.remove(&op);
        if let Some(names) = table.and_then(|t| self.tables.get_mut(&t)) {
            // only if the entry is this op: a duplicate name keeps its first definition
            if names.get(&name).is_some_and(|&(def, _)| def == op) {
                names.remove(&name);
            }
        }
    }

    /// Defines `name` as `op` in `table`: a symbol made after the tables were built (an instance of
    /// a generic function). A name already there keeps its first definition.
    pub fn define(&mut self, table: OpId, name: IdentifierId, op: OpId, at: TokenIndex) {
        self.tables
            .entry(table)
            .or_default()
            .entry(name)
            .or_insert((op, at));
    }

    /// The symbol `name` defined directly in `table`.
    pub fn lookup(&self, table: OpId, name: IdentifierId) -> Option<OpId> {
        self.tables.get(&table)?.get(&name).map(|&(op, _)| op)
    }

    /// The symbol `name` defined directly in `table`, together with its definition token.
    pub fn lookup_with_token(&self, table: OpId, name: IdentifierId) -> Option<(OpId, TokenIndex)> {
        self.tables.get(&table)?.get(&name).copied()
    }

    /// Every symbol defined directly in `table` as `(name, op, def_token)`.
    pub fn defs_in(&self, table: OpId) -> impl Iterator<Item = (IdentifierId, OpId, TokenIndex)> + '_ {
        self.tables
            .get(&table)
            .into_iter()
            .flat_map(|names| names.iter().map(|(&n, &(op, tok))| (n, op, tok)))
    }

    /// Every definition across all symbol tables as `(table, name, op, def_token)`.
    pub fn all_defs(&self) -> impl Iterator<Item = (OpId, IdentifierId, OpId, TokenIndex)> + '_ {
        self.tables.iter().flat_map(|(&table, names)| {
            names
                .iter()
                .map(move |(&n, &(op, tok))| (table, n, op, tok))
        })
    }

    /// Every name defined in `table`.
    pub fn names(&self, table: OpId) -> impl Iterator<Item = IdentifierId> + '_ {
        self.tables
            .get(&table)
            .into_iter()
            .flat_map(|names| names.keys().copied())
    }

    /// The op a reference names, or the index of the first segment that names nothing.
    pub fn resolve(
        &self,
        module: &Module,
        use_: &SymbolUse,
    ) -> Result<OpId, (usize, Option<OpId>)> {
        let mut table = module.enclosing_table(use_.block);
        let mut found = None;
        for (i, &segment) in use_.path.iter().enumerate() {
            let Some(t) = table else {
                return Err((i, None));
            };
            // a definition that was erased since the tables were built is not there any more
            let Some(op) = self
                .lookup(t, segment)
                .filter(|&op| module.ops.get(op).is_some())
            else {
                return Err((i, Some(t)));
            };
            found = Some(op);
            // the next segment is looked up inside this symbol, which must be a table
            table = module
                .op(op)
                .flags
                .contains(OpFlags::SYMBOL_TABLE)
                .then_some(op);
        }
        found.ok_or((0, None))
    }

    /// Resolves every reference, remembering the results (see [`Self::resolved`]). With `par`
    /// the lookups run on several threads; the results are gathered in order.
    pub fn resolve_all(
        &mut self,
        module: &Module,
        uses: Vec<SymbolUse>,
        par: bool,
    ) -> Vec<SymbolError> {
        let mut errors = Vec::new();
        let results: Vec<Result<OpId, (usize, Option<OpId>)>> = if par && uses.len() >= PAR_MIN {
            use rayon::prelude::*;
            uses.par_iter().map(|u| self.resolve(module, u)).collect()
        } else {
            uses.iter().map(|u| self.resolve(module, u)).collect()
        };
        for (use_, result) in uses.into_iter().zip(results) {
            match result {
                Ok(op) => self.resolved.push((use_, Some(op))),
                // a name the host provides is there, though no op of the module is it
                Err(_) if module.is_extern(&use_.path) => self.resolved.push((use_, None)),
                Err((segment, table)) => {
                    errors.push(SymbolError::Unresolved {
                        use_: use_.clone(),
                        segment,
                        table,
                    });
                    self.resolved.push((use_, None));
                }
            }
        }
        errors
    }

    /// Every reference and what it resolved to (`None` if it did not).
    pub fn resolved(&self) -> &[(SymbolUse, Option<OpId>)] {
        &self.resolved
    }
}

impl Module {
    /// The generic symbol whose header the type parameters used at `op` belong to: `op` itself when it has a `generics` attribute (a generic
    /// function or `type.def`), else the nearest op around it that has one. `None` outside every generic symbol.
    pub fn enclosing_generic(&self, ctx: &super::context::Context, mut op: OpId) -> Option<OpId> {
        use super::attr::AttrValue;
        let key = self.keys.generics;
        // ops nest finitely; the bound only guards against a malformed parent chain
        for _ in 0..self.ops.len() + 1 {
            let data = self.ops.get(op)?;
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs) {
                if items.iter().any(|(k, _)| *k == key) {
                    return Some(op);
                }
            }
            let region = self.blocks.get(data.parent)?.parent;
            op = self.regions.get(region)?.parent;
        }
        None
    }

    /// The nearest symbol-table op around `block`: the op owning the region that holds it, or
    /// that op's own nearest table when it is not one.
    pub fn enclosing_table(&self, mut block: BlockId) -> Option<OpId> {
        // regions nest finitely; the bound only guards against a malformed parent chain
        for _ in 0..self.blocks.len() + 1 {
            let region = self.blocks.get(block)?.parent;
            let owner = self.regions.get(region)?.parent;
            let op = self.ops.get(owner)?;
            if op.flags.contains(OpFlags::SYMBOL_TABLE) {
                return Some(owner);
            }
            block = op.parent;
        }
        None
    }
}
