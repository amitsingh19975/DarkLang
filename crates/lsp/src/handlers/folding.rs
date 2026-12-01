//! `textDocument/foldingRange` for regions, blocks, `asm.block` bodies, dicts/lists, and comment groups.

use dark_lang_dil::parser::cst::{NodeId, node::NodeKind};
use lsp_types::{FoldingRange, FoldingRangeKind};

use crate::{analysis::Analysis, index::node_byte_span};

pub fn handle(analysis: &Analysis) -> Vec<FoldingRange> {
    let mut ranges = Vec::new();

    // 1. Fold multiline CST regions, blocks, asm bodies, and attribute dicts/lists.
    for i in 0..analysis.cst.nodes.len() {
        let id = NodeId::new(i as i32);
        let kind = analysis.cst.node(id).kind;
        let foldable = matches!(
            kind,
            NodeKind::Region
                | NodeKind::Block
                | NodeKind::AsmBody
                | NodeKind::AttrDict
                | NodeKind::AttrList
        );
        if !foldable {
            continue;
        }
        let Some(span) = node_byte_span(&analysis.buf, &analysis.cst, id) else {
            continue;
        };
        let r = analysis.line_index.range(&analysis.source, span);
        if r.end.line > r.start.line {
            ranges.push(FoldingRange {
                start_line: r.start.line,
                start_character: None,
                end_line: r.end.line,
                end_character: None,
                kind: Some(FoldingRangeKind::Region),
                collapsed_text: None,
            });
        }
    }

    // 2. Fold consecutive single-line `//` comment runs.
    let mut comment_lines: Vec<u32> = analysis
        .buf
        .comments
        .iter()
        .map(|c| analysis.line_index.position(&analysis.source, c.span.start()).line)
        .collect();
    comment_lines.sort_unstable();
    comment_lines.dedup();

    let mut run_start = None;
    let mut run_end = 0u32;
    for line in comment_lines {
        match run_start {
            None => {
                run_start = Some(line);
                run_end = line;
            }
            Some(_) if line == run_end + 1 => {
                run_end = line;
            }
            Some(s) => {
                if run_end > s {
                    ranges.push(FoldingRange {
                        start_line: s,
                        start_character: None,
                        end_line: run_end,
                        end_character: None,
                        kind: Some(FoldingRangeKind::Comment),
                        collapsed_text: None,
                    });
                }
                run_start = Some(line);
                run_end = line;
            }
        }
    }
    if let Some(s) = run_start {
        if run_end > s {
            ranges.push(FoldingRange {
                start_line: s,
                start_character: None,
                end_line: run_end,
                end_character: None,
                kind: Some(FoldingRangeKind::Comment),
                collapsed_text: None,
            });
        }
    }

    ranges
}
