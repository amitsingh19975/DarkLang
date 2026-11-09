//! Capture tables: `~name = [ part = loc(…), … ]` at the top of a module, and `~name` after an op, which tags the op's location with the table
//! (`Loc::Tagged`). Like aliases, the tables are collected first (an op may come before its table) and converted on first use.

use dark_lang_diagnostics::errors::diganostic_error::{
    DuplicateAlias, DuplicateCapture, UnknownAlias,
};

use super::*;
use crate::parser::ir::loc::{CaptureTable, CaptureTableId, Loc, LocId};

#[derive(Clone)]
pub(super) struct TableDef {
    node: NodeId,
    made: Option<CaptureTableId>,
}

impl Converter<'_> {
    pub(super) fn collect_capture_tables(&mut self) {
        for item in self.child_nodes(self.cst.root) {
            if self.kind(item) != NodeKind::CaptureTable {
                continue;
            }
            let Some(name) = self.find(item, NodeKind::Name) else {
                continue;
            };
            let name = self.name_text(name);
            if self.capture_tables.contains_key(&name) {
                // the first definition is the one used
                let at = self.loc(item);
                self.error(at, DuplicateAlias::diag(&name, "capture table"));
                continue;
            }
            self.capture_tables.insert(
                name,
                TableDef {
                    node: item,
                    made: None,
                },
            );
        }
    }

    /// The table `~name` stands for; unknown names are reported.
    fn capture_table(&mut self, name: &str, at: impl Into<Where>) -> Option<CaptureTableId> {
        let Some(def) = self.capture_tables.get(name).cloned() else {
            self.error(at, UnknownAlias::diag(name, "capture table"));
            return None;
        };
        if let Some(made) = def.made {
            return Some(made);
        }
        let mut entries = Vec::new();
        for entry in self.child_nodes(def.node) {
            if self.kind(entry) != NodeKind::CaptureEntry {
                continue;
            }
            let (Some(part), Some(loc)) = (
                self.find(entry, NodeKind::Name),
                self.find(entry, NodeKind::Loc),
            ) else {
                continue;
            };
            let part = self.name_text(part);
            let part_id = self.module.intern_ident(&part);
            if entries.iter().any(|(n, _)| *n == part_id) {
                let at = self.loc(entry);
                self.error(at, DuplicateCapture::diag(&part, name));
                continue;
            }
            let loc = self.location(loc);
            entries.push((part_id, loc));
        }
        let id = self.module.add_capture_table(CaptureTable {
            name: self.module.intern_ident(name),
            entries,
        });
        if !id.is_valid() {
            return None;
        }
        if let Some(def) = self.capture_tables.get_mut(name) {
            def.made = Some(id);
        }
        Some(id)
    }

    /// The location of an op written `… ~table loc(…)`: `base` (the written `loc(…)`, if any) tagged with the table.
    pub(super) fn tagged_location(&mut self, base: LocId, tag: NodeId) -> LocId {
        let Some(name) = self.find(tag, NodeKind::Name) else {
            return base;
        };
        let name = self.name_text(name);
        let at = self.loc(tag);
        let Some(table) = self.capture_table(&name, at) else {
            return base;
        };
        let base = if base.is_valid() {
            base
        } else {
            self.module.add_location(Loc::Unknown)
        };
        self.module.add_location(Loc::Tagged { base, table })
    }
}
