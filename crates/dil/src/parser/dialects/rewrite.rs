//! The `rewrite` dialect: high-level algebraic rewrite rules (`rewrite.rule`) and e-class lattice
//! facts (`rewrite.fact`) consumed by the Stage 1 high-level e-graph pass (`hl-egraph`).
//!
//! Both ops are compile-time metadata at module top-level: they carry zero runtime state, are
//! skipped by the VM, and lower to nothing (`Ok(true)` with empty emit) before MLIR translation.

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dialect::{
        dialect::IrDialect,
        lsp::{
            DialectLsp, LspCompletionItem, LspCompletionKind, LspContext, LspInlayHint,
            LspInlayKind, LspSignature, line_op_and_rest, push_matching_items,
        },
        match_rule::MatchRule,
    },
    flags::OpFlags,
    ids::OpId,
    mlir::MlirEmit,
    module::Module,
};

crate::define_dialect_ops!(
    RewriteOp,
    crate::parser::ir::dialect::op_id::DialectKind::Rewrite,
    "rewrite",
    {
        RULE => "rule",
        FACT => "fact",
    }
);

#[derive(Debug, Default)]
pub struct RewriteDialect;

impl IrDialect for RewriteDialect {
    fn op_dialect_id(&self) -> u16 {
        RewriteOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        RewriteOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        RewriteOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    fn name(&self) -> &'static str {
        "rewrite"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("rewrite.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["rewrite.rule", "rewrite.fact"]
    }

    fn op_flags(&self, _name: &str) -> OpFlags {
        // Module-level declarations must not be marked `PURE`, or DCE in `simplify` would erase them.
        OpFlags::empty()
    }

    fn as_lsp(&self) -> Option<&dyn DialectLsp> {
        Some(self)
    }

    fn mlir_convert(
        &self,
        _ctx: &Context,
        module: &Module,
        op: OpId,
        emit: &mut MlirEmit,
    ) -> Result<bool, String> {
        let name = module.get_string(module.op(op).name);
        if matches!(name, "rewrite.rule" | "rewrite.fact") {
            // Metadata only: erase cleanly before MLIR/LLVM lowering.
            emit.replace_with(&[]);
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

/// Collects distinct `@fact` names declared by `"rewrite.fact"` ops in `module`.
fn module_facts(ctx: &Context, module: &Module) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let fact_op = module.intern_string("rewrite.fact");
    let name_k = module.attr_key("name");
    let join_k = module.attr_key("join");
    for (_, op) in module.ops.iter() {
        if op.name != fact_op {
            continue;
        }
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) else {
            continue;
        };
        let Some(name) = items.iter().find(|(k, _)| *k == name_k).and_then(|(_, v)| {
            match ctx.get_attr(*v)? {
                AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
                _ => None,
            }
        }) else {
            continue;
        };
        let join = items
            .iter()
            .find(|(k, _)| *k == join_k)
            .and_then(|(_, v)| match ctx.get_attr(*v)? {
                AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
                _ => None,
            })
            .unwrap_or_else(|| "or".to_owned());
        if !out.iter().any(|(n, _)| n == &name) {
            out.push((name, join));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Reads an attribute that may be either a single string or a list of strings (e.g. `lhs`, `rhs`).
fn attr_str_list<'m>(ctx: &Context, module: &'m Module, op: OpId, key: &str) -> Option<Vec<&'m str>> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let k = module.attr_key(key);
    let (_, v) = items.iter().find(|(ik, _)| *ik == k)?;
    match ctx.get_attr(*v)? {
        AttrValue::Str(s, _) => Some(vec![module.get_string(*s)]),
        AttrValue::List(list, _) => {
            let mut out = Vec::with_capacity(list.len());
            for item in list {
                let AttrValue::Str(s, _) = item else { return None };
                out.push(module.get_string(*s));
            }
            Some(out)
        }
        _ => None,
    }
}

impl DialectLsp for RewriteDialect {
    fn hover_op(&self, lsp: &LspContext<'_>, op: OpId, op_name: &str) -> Option<String> {
        match op_name {
            "rewrite.fact" => {
                let mut out = String::from(
                    "Declares a user-defined e-class lattice fact propagated by `hl-egraph`.",
                );
                if let Some(name) = lsp.op_attr_str(op, "name") {
                    out.push_str(&format!("\n\nFact: `{name}`"));
                }
                let join = lsp.op_attr_str(op, "join").unwrap_or("or");
                let join_desc = match join {
                    "or" => "boolean OR (`false < true`)",
                    "and" => "boolean AND (`true < false`)",
                    "agree" => "flat equality lattice (top on disagreement)",
                    "intersect" => "integer interval intersection `[lo, hi]`",
                    _ => "lattice join",
                };
                out.push_str(&format!("\n\nJoin: `{join}` — {join_desc}"));
                Some(out)
            }
            "rewrite.rule" => {
                if let Some(fact) = lsp.op_attr_str(op, "fact") {
                    let mut out = format!(
                        "Propagates e-class lattice fact `{fact}` during Stage 1 `hl-egraph` saturation."
                    );
                    if let Some(lhs) = lsp.op_attr_str(op, "lhs") {
                        out.push_str(&format!("\n\nPattern: `{lhs}`"));
                    }
                    if let Some(val) = lsp.op_attr_str(op, "value") {
                        out.push_str(&format!("\n\nValue: `{val}`"));
                    }
                    return Some(out);
                }
                let mut out = String::from(
                    "High-level algebraic rewrite rule applied by Stage 1 `hl-egraph` with DAG-aware `@cost` extraction.",
                );
                if let Some(name) = lsp.op_attr_str(op, "name") {
                    out.push_str(&format!("\n\nRule: `{name}`"));
                }
                let dir = lsp.op_attr_str(op, "dir").unwrap_or("->");
                out.push_str(&format!(
                    "\n\nDirection: `{dir}` ({})",
                    if dir == "<->" { "bidirectional equivalence" } else { "directed rewrite" }
                ));
                if let Some(lhs) = attr_str_list(lsp.ctx, lsp.module, op, "lhs") {
                    let s = lhs.iter().map(|p| format!("`{p}`")).collect::<Vec<_>>().join(", ");
                    out.push_str(&format!("\n\nLHS: {s}"));
                }
                if let Some(rhs) = attr_str_list(lsp.ctx, lsp.module, op, "rhs") {
                    let s = rhs.iter().map(|p| format!("`{p}`")).collect::<Vec<_>>().join(", ");
                    out.push_str(&format!("\n\nRHS: {s}"));
                }
                if let Some(guard) = lsp.op_attr_str(op, "guard") {
                    out.push_str(&format!("\n\nGuard: `{guard}`"));
                }
                Some(out)
            }
            _ => None,
        }
    }

    fn completions(
        &self,
        lsp: &LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<LspCompletionItem>,
    ) {
        let bare = token.trim_matches('"');
        if bare == "rewrite." || bare.starts_with("rewrite.") {
            if "rewrite.fact".starts_with(bare) {
                out.push(
                    LspCompletionItem::new("rewrite.fact", LspCompletionKind::Op)
                        .with_detail("e-class lattice fact declaration")
                        .with_doc("Declares a lattice fact propagated across e-classes by `hl-egraph`.")
                        .with_snippet(
                            "\"rewrite.fact\"() {name = \"${1:Sorted}\", join = \"${2|or,and,agree,intersect|}\"} : () -> ()",
                        ),
                );
            }
            if "rewrite.rule".starts_with(bare) {
                out.push(
                    LspCompletionItem::new("rewrite.rule", LspCompletionKind::Op)
                        .with_detail("algebraic rewrite rule for hl-egraph")
                        .with_doc(
                            "Defines a directed (`->`), bidirectional (`<->`), multi-pattern join, or `@fact` propagation rule for `hl-egraph`.",
                        )
                        .with_snippet(
                            "\"rewrite.rule\"() {name = \"${1:rule_name}\", lhs = \"(${2:@f ?x})\", rhs = \"${3:?x}\", dir = \"${4|->,<->|}\"} : () -> ()",
                        ),
                );
            }
            return;
        }
        // Inside a `rewrite.fact` attribute dictionary: offer lattice join modes.
        if line_prefix.contains("rewrite.fact") && line_prefix.contains("join") {
            push_matching_items(
                &[
                    ("\"or\"", "boolean OR lattice (`false < true`)"),
                    ("\"and\"", "boolean AND lattice (`true < false`)"),
                    ("\"agree\"", "flat equality lattice"),
                    ("\"intersect\"", "integer interval intersection `[lo, hi]`"),
                ],
                LspCompletionKind::EnumMember,
                token,
                out,
            );
            return;
        }
        // Inside a `rewrite.rule` attribute dictionary: offer declared fact names or directions.
        if line_prefix.contains("rewrite.rule") {
            if line_prefix.contains("dir") {
                push_matching_items(
                    &[
                        ("\"->\"", "directed rewrite rule"),
                        ("\"<->\"", "bidirectional equivalence rule"),
                    ],
                    LspCompletionKind::EnumMember,
                    token,
                    out,
                );
            } else if line_prefix.contains("fact") || line_prefix.contains("guard") {
                let prefix = token.trim_matches('"');
                for (fname, join) in module_facts(lsp.ctx, lsp.module) {
                    if !prefix.is_empty() && !fname.starts_with(prefix) {
                        continue;
                    }
                    out.push(
                        LspCompletionItem::new(format!("\"{fname}\""), LspCompletionKind::EnumMember)
                            .with_detail(format!("@fact (join = {join})"))
                            .with_doc(format!("E-class lattice fact `{fname}` declared in this module.")),
                    );
                }
            }
        }
    }

    fn signature_help(
        &self,
        _lsp: &LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
    ) -> Option<LspSignature> {
        let (op, rest) = line_op_and_rest(line_prefix)?;
        if rest.is_empty() {
            return None;
        }
        let (label, doc, params): (&str, &str, &[&str]) = match op {
            "rewrite.fact" => (
                "\"rewrite.fact\"() {name = \"Fact\", join = \"or\" | \"and\" | \"agree\" | \"intersect\"} : () -> ()",
                "Declares an e-class lattice fact for `hl-egraph`.",
                &["name = \"Fact\"", "join = \"or\""],
            ),
            "rewrite.rule" => (
                "\"rewrite.rule\"() {name = \"...\", lhs = \"(...)\", rhs = \"(...)\", dir = \"->\" | \"<->\", guard = \"(...)\"} : () -> ()",
                "Declares an algebraic rewrite, multi-pattern join (`lhs = [...]`, `rhs = [...]`), or fact rule (`fact = \"...\"`, `lhs = \"...\"`, `value = \"...\"`).",
                &["name / fact", "lhs", "rhs / value", "dir", "guard"],
            ),
            _ => return None,
        };
        let active = if op == "rewrite.fact" {
            u32::from(rest.contains("join"))
        } else if rest.contains("guard") {
            4
        } else if rest.contains("dir") {
            3
        } else if rest.contains("rhs") || rest.contains("value") {
            2
        } else if rest.contains("lhs") {
            1
        } else {
            0
        };
        Some(LspSignature {
            label: label.to_owned(),
            documentation: Some(doc.to_owned()),
            parameters: params.iter().map(|s| (*s).to_owned()).collect(),
            active_parameter: Some(active.min(params.len().saturating_sub(1) as u32)),
        })
    }

    fn inlay_hints(
        &self,
        lsp: &LspContext<'_>,
        op: OpId,
        op_name: &str,
        out: &mut Vec<LspInlayHint>,
    ) {
        let name_span = lsp.module.op(op).name_span;
        let Some(ts) = lsp.module.spans.try_get(&name_span).copied() else {
            return;
        };
        let Some(tok_info) = lsp.module.buf.try_get_token_info(ts.start_index()) else {
            return;
        };
        let line_start = tok_info.offset as usize;
        let rest = lsp.source.get(line_start..).unwrap_or("");
        let line_end = rest.find('\n').map_or(rest.len(), |n| n);
        let offset = line_start + line_end;
        match op_name {
            "rewrite.fact" => {
                let join = lsp.op_attr_str(op, "join").unwrap_or("or");
                out.push(LspInlayHint {
                    offset,
                    label: format!(" /*lattice: {join}*/"),
                    kind: LspInlayKind::Type,
                    tooltip: Some(format!("e-class lattice join mode `{join}`")),
                });
            }
            "rewrite.rule" => {
                let label = if let Some(fact) = lsp.op_attr_str(op, "fact") {
                    format!(" /*fact: {fact}*/")
                } else if let Some(lhs) = attr_str_list(lsp.ctx, lsp.module, op, "lhs")
                    && lhs.len() > 1
                {
                    format!(" /*join: {} patterns*/", lhs.len())
                } else {
                    let dir = lsp.op_attr_str(op, "dir").unwrap_or("->");
                    if lsp.has_op_attr(op, "guard") {
                        format!(" /*{dir} guarded*/")
                    } else {
                        format!(" /*{dir}*/")
                    }
                };
                out.push(LspInlayHint {
                    offset,
                    label,
                    kind: LspInlayKind::Parameter,
                    tooltip: Some("hl-egraph rewrite rule summary".to_owned()),
                });
            }
            _ => {}
        }
    }
}
