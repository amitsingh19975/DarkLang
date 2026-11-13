//! Recording symbol definitions and references while converting, and resolving them at the end
//! (see `ir::symbols` for the rules).

use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::errors::diganostic_error::{DuplicateSymbol, FirstSymbol};
use smallvec::SmallVec;

use super::*;
use crate::parser::{
    ir::{
        ids::OpId,
        symbols::{SymbolDef, SymbolError, SymbolTables, SymbolUse},
    },
};

impl Converter<'_> {
    /// `op` defines the symbol `name`.
    pub(super) fn record_symbol_def(&mut self, op: OpId, name: IdentifierId, at: TokenIndex) {
        let block = self.module.op(op).parent;
        self.symbol_defs.push(SymbolDef {
            block,
            name,
            op,
            at,
        });
    }

    /// A reference `path`, made from the op being converted. Inside an alias it is held back and
    /// replayed wherever the alias is used.
    pub(super) fn record_symbol_use(
        &mut self,
        path: SmallVec<[IdentifierId; 2]>,
        at: Where,
        ends: SmallVec<[TokenIndex; 2]>,
    ) {
        match self.alias_syms.last_mut() {
            Some(frame) => frame.push((path, ends)),
            None => self.symbol_uses.push(SymbolUse {
                block: self.cur_block,
                op: OpId::INVALID,
                path,
                at: at.first,
                ends,
            }),
        }
    }

    /// Builds the symbol tables and resolves every reference, reporting duplicates (E064, with
    /// the first definition as a note). Names that resolve to nothing are left for the structural verifier (E063, with a suggestion).
    pub(super) fn resolve_symbols(&mut self) {
        let defs = std::mem::take(&mut self.symbol_defs);
        let uses = std::mem::take(&mut self.symbol_uses);

        let (mut tables, duplicates) = SymbolTables::build(&self.module, &defs, self.par);
        for error in duplicates {
            if let SymbolError::Duplicate {
                name,
                first,
                second,
                ..
            } = error
            {
                let name = self.module.get_ident(name);
                self.has_error = true;
                self.emitter
                    .error(second, DuplicateSymbol::diag(name))
                    .group(|g| g.note_at_loc(first, FirstSymbol::diag(name).message))
                    .emit()
                    .ok();
            }
        }

        // (a name nothing defines is not reported here: the structural verifier does, once the host has said which names it provides (`Module::externs`))
        let _ = tables.resolve_all(&self.module, uses, self.par);
        self.module.symbols = tables;
    }

}
