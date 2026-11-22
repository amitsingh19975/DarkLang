//! Document outline (`textDocument/documentSymbol`) and workspace symbol search (`workspace/symbol`).

use dark_lang_dil::parser::ir::ids::OpId;
use lsp_types::{
    DocumentSymbol, DocumentSymbolResponse, Location, Range, SymbolInformation, SymbolKind,
};

use crate::{
    analysis::Analysis,
    index::{AliasKind, SymbolKindTag},
    workspace::WorkspaceIndex,
};

#[allow(deprecated)]
pub fn document_symbols(analysis: &Analysis) -> DocumentSymbolResponse {
    let mut top = Vec::new();

    // 1. Aliases (`#attr`, `!type`).
    let mut aliases: Vec<_> = analysis.index.aliases.values().collect();
    aliases.sort_by_key(|a| a.def_span.start());
    for alias in aliases {
        let range = analysis.line_index.range(&analysis.source, alias.full_span);
        let selection_range = analysis.line_index.range(&analysis.source, alias.def_span);
        top.push(DocumentSymbol {
            name: format!("{}{}", alias.kind.sigil(), alias.name),
            detail: Some(alias.rhs_text.clone()),
            kind: match alias.kind {
                AliasKind::Attr => SymbolKind::CONSTANT,
                AliasKind::Type => SymbolKind::TYPE_PARAMETER,
            },
            tags: None,
            deprecated: None,
            range,
            selection_range,
            children: None,
        });
    }

    // 2. Top-level ops in the module root (modules, functions, type.defs, globals).
    let root_block = analysis.module.module_block();
    for op_id in analysis.module.block_ops(root_block) {
        if let Some(sym) = build_op_symbol(analysis, op_id) {
            top.push(sym);
        }
    }

    top.sort_by_key(|s| (s.range.start.line, s.range.start.character));
    DocumentSymbolResponse::Nested(top)
}

#[allow(deprecated)]
fn build_op_symbol(analysis: &Analysis, op_id: OpId) -> Option<DocumentSymbol> {
    let entry = analysis.index.symbols.get(&op_id)?;
    let def_span = entry.def_span.or(entry.op_span)?;
    let selection_range = analysis.line_index.range(&analysis.source, def_span);

    let mut children = Vec::new();
    let op = analysis.module.op(op_id);
    for &reg_id in &op.regions {
        let region = analysis.module.region(reg_id);
        for &blk_id in &region.blocks {
            // Nested symbols (e.g. inside `module @m { ... }`).
            for nested_op in analysis.module.block_ops(blk_id) {
                if let Some(child) = build_op_symbol(analysis, nested_op) {
                    children.push(child);
                }
            }
            // Labeled basic blocks inside functions.
            if entry.kind == SymbolKindTag::Function {
                if let Some(blk) = analysis.index.blocks.get(&blk_id) {
                    if let Some(hspan) = blk.header_span {
                        let r = analysis.line_index.range(&analysis.source, hspan);
                        let detail = if blk.args.is_empty() {
                            None
                        } else {
                            Some(
                                blk.args
                                    .iter()
                                    .map(|(n, t)| format!("{n}: {t}"))
                                    .collect::<Vec<_>>()
                                    .join(", "),
                            )
                        };
                        children.push(DocumentSymbol {
                            name: format!("^{}", blk.label),
                            detail,
                            kind: SymbolKind::KEY,
                            tags: None,
                            deprecated: None,
                            range: r,
                            selection_range: r,
                            children: None,
                        });
                    }
                }
            }
        }
    }

    // Compute enclosing range covering `selection_range` and all children.
    let mut range = selection_range;
    for c in &children {
        if c.range.start < range.start {
            range.start = c.range.start;
        }
        if c.range.end > range.end {
            range.end = c.range.end;
        }
    }

    Some(DocumentSymbol {
        name: format!("@{}", entry.name),
        detail: Some(entry.signature.clone()),
        kind: symbol_kind(entry.kind),
        tags: None,
        deprecated: None,
        range,
        selection_range,
        children: (!children.is_empty()).then_some(children),
    })
}

#[allow(deprecated)]
pub fn workspace_symbols(
    workspace: &WorkspaceIndex,
    query: &str,
) -> Vec<SymbolInformation> {
    let q = query.to_ascii_lowercase();
    workspace
        .all_symbols()
        .into_iter()
        .filter(|s| q.is_empty() || s.name.to_ascii_lowercase().contains(&q))
        .map(|s| SymbolInformation {
            name: format!("@{}", s.name),
            kind: symbol_kind(s.kind),
            tags: None,
            deprecated: None,
            location: Location {
                uri: s.uri,
                range: s.range,
            },
            container_name: s.container,
        })
        .collect()
}

pub fn symbol_kind(tag: SymbolKindTag) -> SymbolKind {
    match tag {
        SymbolKindTag::Module => SymbolKind::MODULE,
        SymbolKindTag::Function => SymbolKind::FUNCTION,
        SymbolKindTag::TypeDef => SymbolKind::STRUCT,
        SymbolKindTag::Global => SymbolKind::VARIABLE,
        SymbolKindTag::Other => SymbolKind::OBJECT,
    }
}

/// Ensures `Range` comparison works cleanly.
#[allow(dead_code)]
fn _range_check(_: Range) {}
