//! `textDocument/hover` handler for SSA values, ops, symbols, blocks, aliases, and types.

use dark_lang_common::index::Index;
use dark_lang_dil::parser::{
    declarative::{Arity, Constraint, OpSpec, TypeRule},
    ir::{flags::OpFlags, value::ValueDef},
};
use lsp_types::{Hover, HoverContents, MarkupContent, MarkupKind, Position};

use crate::{
    analysis::{Analysis, format_attrs, format_op_header, format_type},
    index::{SymbolKindTag, TargetKind},
};

pub fn handle(analysis: &Analysis, pos: Position) -> Option<Hover> {
    let offset = analysis.line_index.offset(&analysis.source, pos);
    let hit = analysis.index.target_at(offset)?;
    let range = analysis.line_index.range(&analysis.source, hit.span);

    let markdown = match &hit.target {
        TargetKind::Value(vid) => {
            let entry = analysis.index.values.get(vid)?;
            let mut out = format!("```dil\n%{}: {}\n```\n", entry.name, entry.ty_text);
            match entry.def {
                ValueDef::OpResult { op } if op.is_valid() => {
                    let header = format_op_header(&analysis.ctx, &analysis.module, op);
                    out.push_str(&format!("\nDefined by:\n```dil\n{header}\n```"));
                }
                ValueDef::BlockArg { block, index } => {
                    let lbl = analysis
                        .index
                        .blocks
                        .get(&block)
                        .map(|b| format!("^{}", b.label))
                        .unwrap_or_else(|| "entry".to_owned());
                    out.push_str(&format!("\nBlock argument #{index} of `{lbl}`"));
                }
                ValueDef::FuncParam { index } => {
                    out.push_str(&format!("\nFunction parameter #{index}"));
                }
                _ => {}
            }
            let uses = entry.use_spans.len();
            out.push_str(&format!(
                "\n\n*{} {}*",
                uses,
                if uses == 1 { "use" } else { "uses" }
            ));
            out
        }
        TargetKind::Block(bid) => {
            let entry = analysis.index.blocks.get(bid)?;
            let args = if entry.args.is_empty() {
                String::new()
            } else {
                let list: Vec<String> = entry
                    .args
                    .iter()
                    .map(|(n, t)| format!("{n}: {t}"))
                    .collect();
                format!("({})", list.join(", "))
            };
            let preds = entry.use_spans.len();
            format!(
                "```dil\n^{}{args}\n```\n\nBasic block • {} incoming {}",
                entry.label,
                preds,
                if preds == 1 { "branch" } else { "branches" }
            )
        }
        TargetKind::Symbol(op_id) => {
            let entry = analysis.index.symbols.get(op_id)?;
            let kind_str = match entry.kind {
                SymbolKindTag::Module => "Module",
                SymbolKindTag::Function => "Function",
                SymbolKindTag::TypeDef => "Type definition",
                SymbolKindTag::Global => "Global",
                SymbolKindTag::Other => "Symbol",
            };
            let mut out = format!("```dil\n{}\n```\n\n{kind_str} `@{}", entry.signature, entry.qualified);
            out.push('`');
            let refs = entry.use_spans.len();
            out.push_str(&format!(
                " • {} {}",
                refs,
                if refs == 1 { "reference" } else { "references" }
            ));
            let op = analysis.module.op(*op_id);
            if op.attrs.is_valid() {
                let attrs = format_attrs(&analysis.ctx, &analysis.module, op.attrs);
                if !attrs.is_empty() && attrs != "{}" {
                    out.push_str(&format!("\n\nAttributes: `{attrs}`"));
                }
            }
            out
        }
        TargetKind::Alias(kind, name) => {
            let entry = analysis.index.aliases.get(&(*kind, name.clone()))?;
            let label = match kind {
                crate::index::AliasKind::Attr => "Attribute alias",
                crate::index::AliasKind::Type => "Type alias",
            };
            let sigil = kind.sigil();
            format!(
                "```dil\n{sigil}{} = {}\n```\n\n{label} • {} {}",
                entry.name,
                entry.rhs_text,
                entry.use_spans.len(),
                if entry.use_spans.len() == 1 {
                    "use"
                } else {
                    "uses"
                }
            )
        }
        TargetKind::Op(op_id) => hover_op(analysis, *op_id)?,
    };

    Some(Hover {
        contents: HoverContents::Markup(MarkupContent {
            kind: MarkupKind::Markdown,
            value: markdown,
        }),
        range: Some(range),
    })
}

fn hover_op(analysis: &Analysis, op_id: dark_lang_dil::parser::ir::ids::OpId) -> Option<String> {
    let op = analysis.module.ops.get(op_id)?;
    let op_name = analysis.module.get_string(op.name);
    let dialect = analysis.module.resolve_dialect(&analysis.ctx, op.dialect);
    let dialect_name = dialect
        .as_ref()
        .map(|d| d.name())
        .or_else(|| op_name.split_once('.').map(|(d, _)| d))
        .unwrap_or("builtin");

    // Build concrete operand -> result type signature for this op instance.
    let in_tys: Vec<String> = op
        .operands
        .iter()
        .map(|u| format_type(&analysis.ctx, &analysis.module, analysis.module.value(u.value).ty))
        .collect();
    let out_tys: Vec<String> = op
        .results
        .iter()
        .map(|&(v, _)| format_type(&analysis.ctx, &analysis.module, analysis.module.value(v).ty))
        .collect();
    let concrete = format!(
        "\"{op_name}\" : ({}) -> ({})",
        in_tys.join(", "),
        out_tys.join(", ")
    );

    let mut out = format!("```dil\n{concrete}\n```\n\nDialect: `{dialect_name}`");

    let flags = describe_flags(op.flags);
    if !flags.is_empty() {
        out.push_str(&format!(" • Flags: `{}`", flags.join(", ")));
    }

    if let Some(d) = dialect.as_ref() {
        if let Some(lsp_ext) = d.as_lsp() {
            if let Some(doc) = lsp_ext.hover_op(&analysis.lsp_context(), op_id, op_name) {
                out.push_str("\n\n");
                out.push_str(&doc);
            }
        }
        if let Some(spec) = d.op_spec(op_name) {
            out.push_str("\n\n");
            out.push_str(&format_op_spec(spec));
        }
    }

    Some(out)
}

pub fn format_op_spec(spec: &OpSpec) -> String {
    let mut out = format!("Format: `{} {}`", spec.name, spec.format);
    if !spec.operands.is_empty() {
        out.push_str("\n\nOperands:");
        for o in spec.operands {
            let arity = match o.arity {
                Arity::One => "1".to_owned(),
                Arity::Exactly(n) => format!("{n}"),
                Arity::Variadic => "0+".to_owned(),
            };
            out.push_str(&format!(
                "\n- `${}` ({arity}): {} ({})",
                o.name,
                describe_constraint(o.constraint),
                describe_type_rule(o.ty)
            ));
        }
    }
    if !spec.results.is_empty() {
        out.push_str("\n\nResults:");
        for r in spec.results {
            out.push_str(&format!(
                "\n- `{}`: {} ({})",
                r.name,
                describe_constraint(r.constraint),
                describe_type_rule(r.ty)
            ));
        }
    }
    out
}

fn describe_flags(flags: OpFlags) -> Vec<&'static str> {
    let mut out = Vec::new();
    if flags.contains(OpFlags::PURE) {
        out.push("pure");
    }
    if flags.contains(OpFlags::TERMINATOR) {
        out.push("terminator");
    }
    if flags.contains(OpFlags::SYMBOL_TABLE) {
        out.push("symbol_table");
    }
    if flags.contains(OpFlags::ISOLATED_FROM_ABOVE) {
        out.push("isolated");
    }
    if flags.contains(OpFlags::IS_CONST) {
        out.push("constant");
    }
    if flags.contains(OpFlags::COMMUTATIVE) {
        out.push("commutative");
    }
    if flags.contains(OpFlags::MAY_LOAD) {
        out.push("may_load");
    }
    if flags.contains(OpFlags::MAY_STORE) {
        out.push("may_store");
    }
    out
}

pub fn describe_constraint(c: Constraint) -> &'static str {
    match c {
        Constraint::Any => "any type",
        Constraint::IntLike => "int-like",
        Constraint::FloatLike => "float-like",
        Constraint::I1Like => "i1-like",
        Constraint::Index => "index",
        Constraint::Ptr => "ptr",
        Constraint::Memref => "memref",
        Constraint::Vector => "vector",
        Constraint::Sized => "sized type",
    }
}

fn describe_type_rule(r: TypeRule) -> String {
    match r {
        TypeRule::Free => "explicit".to_owned(),
        TypeRule::Same(n) => format!("same as `${n}`"),
        TypeRule::BoolLike(n) => format!("i1-like of `${n}`"),
        TypeRule::Element(n) => format!("element of `${n}`"),
        TypeRule::Index => "index".to_owned(),
        TypeRule::I1 => "i1".to_owned(),
        TypeRule::Ptr => "ptr".to_owned(),
    }
}
