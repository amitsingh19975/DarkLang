//! Signature help (`textDocument/signatureHelp`) for `func.call @sym(...)`, `DialectLsp` hooks,
//! and declarative `OpSpec` operations.

use lsp_types::{
    Documentation, MarkupContent, MarkupKind, ParameterInformation, ParameterLabel, Position,
    SignatureHelp, SignatureInformation,
};

use crate::{
    analysis::Analysis,
    handlers::hover::describe_constraint,
    index::SymbolKindTag,
};

pub fn handle(analysis: &Analysis, pos: Position) -> Option<SignatureHelp> {
    let offset = analysis.line_index.offset(&analysis.source, pos);
    let prefix = line_prefix(&analysis.source, offset);

    // Case 1: Inside a call's argument list `...@callee(arg0, arg1...`
    if let Some((sym_name, active_param)) = call_context(prefix) {
        if let Some(sig) = symbol_signature(analysis, sym_name) {
            return Some(SignatureHelp {
                signatures: vec![sig],
                active_signature: Some(0),
                active_parameter: Some(active_param),
            });
        }
    }

    // Case 2: Dialect-supplied signature help via `DialectLsp` (e.g. `arith.cmpi`, custom ops).
    let lsp_ctx = analysis.lsp_context();
    {
        let reg = analysis.ctx.registry.read();
        for dialect in reg.dialects() {
            if let Some(ext) = dialect.as_lsp() {
                if let Some(sig) = ext.signature_help(&lsp_ctx, offset, prefix) {
                    let params = sig
                        .parameters
                        .into_iter()
                        .map(|p| ParameterInformation {
                            label: ParameterLabel::Simple(p),
                            documentation: None,
                        })
                        .collect();
                    return Some(SignatureHelp {
                        signatures: vec![SignatureInformation {
                            label: sig.label,
                            documentation: sig.documentation.map(|value| {
                                Documentation::MarkupContent(MarkupContent {
                                    kind: MarkupKind::Markdown,
                                    value,
                                })
                            }),
                            parameters: Some(params),
                            active_parameter: None,
                        }],
                        active_signature: Some(0),
                        active_parameter: sig.active_parameter,
                    });
                }
            }
        }
    }

    // Case 3: Inside a declarative op's operand list (e.g. `arith.addi %a, %b`).
    if let Some((op_name, active_param)) = op_context(prefix) {
        let reg = analysis.ctx.registry.read();
        if let Some(dialect_name) = op_name.split('.').next() {
            if let Some(dialect) = reg.by_name(dialect_name) {
                if let Some(spec) = dialect.op_spec(op_name) {
                    if !spec.operands.is_empty() {
                        let params: Vec<ParameterInformation> = spec
                            .operands
                            .iter()
                            .map(|o| ParameterInformation {
                                label: ParameterLabel::Simple(format!(
                                    "{}: {}",
                                    o.name,
                                    describe_constraint(o.constraint)
                                )),
                                documentation: None,
                            })
                            .collect();
                        let label_args = spec
                            .operands
                            .iter()
                            .map(|o| format!("{}: {}", o.name, describe_constraint(o.constraint)))
                            .collect::<Vec<_>>()
                            .join(", ");
                        let results = spec
                            .results
                            .iter()
                            .map(|r| describe_constraint(r.constraint))
                            .collect::<Vec<_>>()
                            .join(", ");
                        let label = if results.is_empty() {
                            format!("{op_name} {label_args}")
                        } else {
                            format!("{op_name} {label_args} -> {results}")
                        };
                        return Some(SignatureHelp {
                            signatures: vec![SignatureInformation {
                                label,
                                documentation: None,
                                parameters: Some(params),
                                active_parameter: None,
                            }],
                            active_signature: Some(0),
                            active_parameter: Some(
                                active_param.min(spec.operands.len().saturating_sub(1) as u32),
                            ),
                        });
                    }
                }
            }
        }
    }

    None
}

fn line_prefix(source: &str, offset: usize) -> &str {
    let end = offset.min(source.len());
    let start = source[..end].rfind('\n').map(|i| i + 1).unwrap_or(0);
    &source[start..end]
}

fn call_context(prefix: &str) -> Option<(&str, u32)> {
    let mut depth = 0i32;
    let mut open_idx = None;
    let mut commas = 0u32;

    for (i, ch) in prefix.char_indices().rev() {
        match ch {
            ')' => depth += 1,
            '(' => {
                if depth == 0 {
                    open_idx = Some(i);
                    break;
                }
                depth -= 1;
            }
            ',' if depth == 0 => commas += 1,
            _ => {}
        }
    }
    let open = open_idx?;
    let mut before = prefix[..open].trim_end();
    if before.ends_with('>') {
        if let Some(lt) = before.rfind('<') {
            before = before[..lt].trim_end();
        }
    }
    let at = before.rfind('@')?;
    let sym = &before[at + 1..];
    if sym.is_empty()
        || !sym
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '.' | '$'))
    {
        return None;
    }
    Some((sym, commas))
}

fn symbol_signature(analysis: &Analysis, name: &str) -> Option<SignatureInformation> {
    let entry = analysis
        .index
        .symbols
        .values()
        .find(|s| s.kind == SymbolKindTag::Function && (s.name == name || s.qualified == name))?;

    let sig = &entry.signature;
    let params = extract_paren_params(sig).map(|list| {
        list.into_iter()
            .map(|p| ParameterInformation {
                label: ParameterLabel::Simple(p),
                documentation: None,
            })
            .collect()
    });
    Some(SignatureInformation {
        label: sig.clone(),
        documentation: None,
        parameters: params,
        active_parameter: None,
    })
}

fn extract_paren_params(sig: &str) -> Option<Vec<String>> {
    let open = sig.find('(')?;
    let close = sig[open..].find(')')? + open;
    let inner = sig[open + 1..close].trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut params = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, ch) in inner.char_indices() {
        match ch {
            '<' | '(' | '[' | '{' => depth += 1,
            '>' | ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                params.push(inner[start..i].trim().to_owned());
                start = i + 1;
            }
            _ => {}
        }
    }
    params.push(inner[start..].trim().to_owned());
    Some(params)
}

fn op_context(prefix: &str) -> Option<(&str, u32)> {
    let rest = match prefix.find('=') {
        Some(eq) => prefix[eq + 1..].trim_start(),
        None => prefix.trim_start(),
    };
    let mut parts = rest.split_whitespace();
    let op_name = parts.next()?;
    if !op_name.contains('.') {
        return None;
    }
    let after_op = &rest[op_name.len()..];
    if after_op.is_empty() {
        return None;
    }
    let commas = after_op.bytes().filter(|&b| b == b',').count() as u32;
    Some((op_name, commas))
}
