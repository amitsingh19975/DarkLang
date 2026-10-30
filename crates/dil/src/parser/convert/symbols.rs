//! Recording symbol definitions and references while converting, and resolving them at the end
//! (see `ir::symbols` for the rules).

use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    errors::diganostic_error::{DuplicateSymbol, FirstSymbol, UnresolvedSymbol},
};
use smallvec::SmallVec;

use super::*;
use crate::parser::{
    ir::{
        ids::OpId,
        symbols::{SymbolDef, SymbolError, SymbolTables, SymbolUse},
    },
    utils::closest_match,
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
    /// the first definition as a note) and unresolved names (E063, with a suggestion).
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

        let unresolved = tables.resolve_all(&self.module, uses, self.par);
        for error in unresolved {
            if let SymbolError::Unresolved {
                use_,
                segment,
                table,
            } = error
            {
                self.report_unresolved(&tables, &use_, segment, table);
            }
        }
        self.module.symbols = tables;
    }

    fn report_unresolved(
        &mut self,
        tables: &SymbolTables,
        use_: &SymbolUse,
        segment: usize,
        table: Option<OpId>,
    ) {
        let shown: Vec<&str> = use_.path[..=segment]
            .iter()
            .map(|&id| self.module.get_ident(id))
            .collect();
        let display = shown
            .iter()
            .map(|s| format!("@{s}"))
            .collect::<Vec<_>>()
            .join("::");
        let wanted = *shown.last().unwrap_or(&"");

        self.has_error = true;
        if self.over_report_cap() {
            return;
        }
        let mut builder = self
            .emitter
            .error(use_.at, UnresolvedSymbol::diag(&display));
        let last = use_.ends.get(segment).copied().unwrap_or(use_.at);
        if let Some(len) = self.marker_len(Where {
            first: use_.at,
            last,
        }) {
            builder = builder.set_primary_marker_len(len);
        }
        match table {
            Some(table) => {
                let names: Vec<&str> = tables
                    .names(table)
                    .map(|id| self.module.get_ident(id))
                    .collect();
                if let Some((suggested, _)) = closest_match(wanted, &names, 3) {
                    let fix = self.replace_fix(
                        Where { first: last, last },
                        suggested,
                        &format!("use `@{suggested}`, the closest name in scope"),
                    );
                    // the fix says it; no separate "did you mean"
                    builder = builder.fix(fix);
                }
            }
            // an earlier segment named something that is not a symbol table
            None if segment > 0 => {
                builder = builder.help(
                    AnnotatedString::builder()
                        .plain(format!(
                            "`@{}` does not contain symbols: only symbol tables (`module`, ...) do",
                            shown[segment - 1]
                        ))
                        .build(),
                );
            }
            None => {}
        }
        builder.emit().ok();
    }
}
