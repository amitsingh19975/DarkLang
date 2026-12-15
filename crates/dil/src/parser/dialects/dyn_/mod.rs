//! The `dyn` dialect: structured dynamic-dispatch ops over trait vtables.
//!
//! ```text
//! %w = dyn.slot_word %vt, "Writer"[0] : index
//! %r = dyn.call %data, %vt, "Writer"[2](%a0, %a1) : (!llvm.ptr, index) -> i64
//! dyn.call %data, %vt, "Writer"[2](%slice_ptr) : (!llvm.ptr) -> ()
//! ```
//!
//! `dyn.call` and `dyn.slot_word` carry the trait identity (`trait`) and logical word index
//! (`slot`) so IR passes (`devirtualize`, `compact-vtables`) can fold constant vtable lookups,
//! perform whole-program single-implementor devirtualization, and prune unused vtable slots
//! before lowering to raw `llvm.getelementptr` + `llvm.load` + `func.call_indirect`.

use dark_lang_diagnostics::errors::diganostic_error::{
    OperandTypeMismatch, ResultArityMismatch, ResultTypeMismatch, UnexpectedOperandCount,
};

use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        attr::AttrValue,
        context::Context,
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
        ids::OpId,
        module::Module,
        types::Type,
    },
    verify::{Finding, TypeEnv, TypeVerify},
};

mod convert;
mod cst_parser;
mod dump;
pub(crate) mod lower;
mod mlir;
mod vm;

crate::define_dialect_ops!(
    DynOp,
    crate::parser::ir::dialect::op_id::DialectKind::Dyn,
    "dyn",
    {
        CALL => "call",
        SLOT_WORD => "slot_word",
    }
);

#[derive(Debug, Default)]
pub struct DynDialect;

pub(crate) const OPS: &[&str] = &["dyn.call", "dyn.slot_word"];

/// Reads the `trait` string attribute on a `dyn.*` op.
pub fn trait_of<'m>(ctx: &Context, module: &'m Module, op: OpId) -> Option<&'m str> {
    let key = module.attr_key("trait");
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let (_, val) = items.iter().find(|(k, _)| *k == key)?;
    match ctx.get_attr(*val)? {
        AttrValue::Str(s, _) => Some(module.get_string(*s)),
        _ => None,
    }
}

/// Reads the non-negative `slot` integer attribute on a `dyn.*` op.
pub fn slot_of(ctx: &Context, module: &Module, op: OpId) -> Option<u32> {
    let key = module.attr_key("slot");
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let (_, val) = items.iter().find(|(k, _)| *k == key)?;
    let n = match ctx.get_attr(*val)? {
        AttrValue::Int(id, _) => module.get_int(*id)?,
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(id, _) => module.get_int(*id)?,
            _ => return None,
        },
        _ => return None,
    };
    u32::try_from(n).ok()
}

impl IrDialect for DynDialect {
    fn op_dialect_id(&self) -> u16 {
        DynOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        DynOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        DynOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    fn name(&self) -> &'static str {
        "dyn"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("dyn.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        OPS
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "dyn.slot_word" => OpFlags::PURE,
            "dyn.call" => OpFlags::CALL,
            _ => OpFlags::empty(),
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn as_type_verifier(&self) -> Option<&dyn TypeVerify> {
        Some(self)
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &Context,
        module: &Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        dump::dump(writer, ctx, module, item)
    }

    fn lowers_to(&self) -> &'static [&'static str] {
        &["llvm"]
    }

    fn lowering_patterns(
        &self,
        to: &str,
        patterns: &mut crate::parser::rewrite::PatternSet,
    ) -> bool {
        if to != "llvm" {
            return false;
        }
        lower::patterns(patterns);
        true
    }

    fn mlir_convert(
        &self,
        ctx: &Context,
        module: &Module,
        op: OpId,
        emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        mlir::convert(ctx, module, op, emit)
    }

    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        vm::exec(frame, op)
    }
}

impl TypeVerify for DynDialect {
    fn checks_op(&self, name: &str) -> bool {
        OPS.contains(&name)
    }

    fn type_findings(&self, env: &TypeEnv<'_>, op: OpId, out: &mut Vec<Finding>) {
        let data = env.module.op(op);
        let name = env.module.get_string(data.name);
        let is_ptr = |ty| matches!(env.ctx.get_type(ty), Some(Type::Ptr));
        match name {
            "dyn.slot_word" => {
                if data.operands.len() != 1 {
                    out.push(Finding {
                        op,
                        diag: UnexpectedOperandCount::diag(name, "1", data.operands.len()),
                    });
                } else {
                    let vt_ty = env.ty(data.operands[0].value);
                    if !is_ptr(vt_ty.base()) {
                        let found = env.show(vt_ty);
                        out.push(Finding {
                            op,
                            diag: OperandTypeMismatch::diag("vtable", name, "!llvm.ptr", &found),
                        });
                    }
                }
                if data.results.len() != 1 {
                    out.push(Finding {
                        op,
                        diag: ResultArityMismatch::diag(name, 1, data.results.len()),
                    });
                } else {
                    let res_ty = env.ty(data.results[0].0);
                    if !matches!(env.ctx.get_type(res_ty.base()), Some(Type::Index | Type::Ptr)) {
                        let found = env.show(res_ty);
                        out.push(Finding {
                            op,
                            diag: ResultTypeMismatch::diag(0, "index or !llvm.ptr", &found, name),
                        });
                    }
                }
            }
            "dyn.call" => {
                if data.operands.len() < 2 {
                    out.push(Finding {
                        op,
                        diag: UnexpectedOperandCount::diag(name, "at least 2", data.operands.len()),
                    });
                } else {
                    let data_ty = env.ty(data.operands[0].value);
                    if !is_ptr(data_ty.base()) {
                        let found = env.show(data_ty);
                        out.push(Finding {
                            op,
                            diag: OperandTypeMismatch::diag("data", name, "!llvm.ptr", &found),
                        });
                    }
                    let vt_ty = env.ty(data.operands[1].value);
                    if !is_ptr(vt_ty.base()) {
                        let found = env.show(vt_ty);
                        out.push(Finding {
                            op,
                            diag: OperandTypeMismatch::diag("vtable", name, "!llvm.ptr", &found),
                        });
                    }
                }
            }
            _ => {}
        }
    }
}

/// Collects distinct `vtable_trait` names declared on `llvm.mlir.global` ops in `module`.
fn module_vtable_traits(ctx: &Context, module: &Module) -> Vec<String> {
    let mut names = Vec::new();
    let global_name = module.intern_string("llvm.mlir.global");
    let key = module.attr_key("vtable_trait");
    for (_, op) in module.ops.iter() {
        if op.name != global_name {
            continue;
        }
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) else {
            continue;
        };
        if let Some((_, v)) = items.iter().find(|(k, _)| *k == key)
            && let Some(AttrValue::Str(s, _)) = ctx.get_attr(*v)
        {
            let tr = module.get_string(*s);
            if !names.iter().any(|n| n == tr) {
                names.push(tr.to_owned());
            }
        }
    }
    names.sort();
    names
}

/// Collects relocation symbol names at `slot` across all `llvm.mlir.global` vtables for `trait_name`.
fn vtable_slot_targets(ctx: &Context, module: &Module, trait_name: &str, slot: u32) -> Vec<String> {
    let mut targets = Vec::new();
    let global_name = module.intern_string("llvm.mlir.global");
    let tr_key = module.attr_key("vtable_trait");
    let pw = module.target.pointer_width() as usize / 8;
    let wanted_off = slot as usize * pw;
    for (op_id, op) in module.ops.iter() {
        if op.name != global_name {
            continue;
        }
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) else {
            continue;
        };
        let matches_trait = items.iter().any(|(k, v)| {
            *k == tr_key
                && matches!(ctx.get_attr(*v), Some(AttrValue::Str(s, _)) if module.get_string(*s) == trait_name)
        });
        if !matches_trait {
            continue;
        }
        if let Ok(relocs) = crate::parser::dialects::llvm::memory::relocations(ctx, module, op_id) {
            for r in relocs {
                if r.offset == wanted_off && !targets.iter().any(|t| t == &r.symbol) {
                    targets.push(r.symbol);
                }
            }
        }
    }
    targets
}

impl crate::parser::ir::dialect::lsp::DialectLsp for DynDialect {
    fn hover_op(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        op: OpId,
        op_name: &str,
    ) -> Option<String> {
        let base = match op_name {
            "dyn.call" => "Calls a trait method through a vtable slot (`%data`, `%vt`, extra args).",
            "dyn.slot_word" => "Loads a pointer-sized word (`size`, `align`, or field byte offset) from a vtable slot.",
            _ => return None,
        };
        let mut out = base.to_owned();
        let tr = lsp.op_attr_str(op, "trait");
        let slot = slot_of(lsp.ctx, lsp.module, op);
        if let Some(tr) = tr {
            out.push_str(&format!("\n\nTrait: `{tr}`"));
        }
        if let Some(slot) = slot {
            let role = match (op_name, slot) {
                ("dyn.slot_word", 0) => " (`size`)",
                ("dyn.slot_word", 1) => " (`align`)",
                ("dyn.slot_word", _) => " (field byte offset)",
                _ => "",
            };
            out.push_str(&format!("\n\nSlot: `{slot}`{role}"));
            if op_name == "dyn.call"
                && let Some(tr) = tr
            {
                let targets = vtable_slot_targets(lsp.ctx, lsp.module, tr, slot);
                if !targets.is_empty() {
                    let list = targets
                        .iter()
                        .map(|s| format!("`@{s}`"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    out.push_str(&format!("\n\nKnown targets: {list}"));
                }
            }
        }
        Some(out)
    }

    fn completions(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{LspCompletionItem, LspCompletionKind};
        // Offer trait names defined by `vtable_trait` globals when typing inside `dyn.call` / `dyn.slot_word`.
        if line_prefix.contains("dyn.call ") || line_prefix.contains("dyn.slot_word ") {
            let prefix = token.trim_matches('"');
            for tr in module_vtable_traits(lsp.ctx, lsp.module) {
                if !prefix.is_empty() && !tr.starts_with(prefix) {
                    continue;
                }
                let quoted = format!("\"{tr}\"");
                out.push(
                    LspCompletionItem::new(quoted.clone(), LspCompletionKind::EnumMember)
                        .with_detail("vtable trait")
                        .with_doc(format!("Trait vtable family `{tr}` declared in this module."))
                        .with_snippet(format!("\"{tr}\"[${{1:0}}]")),
                );
            }
            return;
        }
        // Offer rich snippet templates when completing `dyn.` ops.
        if token == "dyn." || token.starts_with("dyn.") {
            if "dyn.call".starts_with(token) {
                out.push(
                    LspCompletionItem::new("dyn.call", LspCompletionKind::Op)
                        .with_detail("virtual trait method call")
                        .with_doc("Calls a trait method through a vtable slot (`%data`, `%vt`, extra args).")
                        .with_snippet("dyn.call ${1:%data}, ${2:%vt}, \"${3:Trait}\"[${4:2}](${5}) : (${6}) -> ${7:()}"),
                );
            }
            if "dyn.slot_word".starts_with(token) {
                out.push(
                    LspCompletionItem::new("dyn.slot_word", LspCompletionKind::Op)
                        .with_detail("vtable word load (size / align / field offset)")
                        .with_doc("Loads a pointer-sized `index` word from a vtable slot.")
                        .with_snippet("dyn.slot_word ${1:%vt}, \"${2:Trait}\"[${3:0}] : index"),
                );
            }
        }
    }

    fn signature_help(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        use crate::parser::ir::dialect::lsp::{LspSignature, active_comma_index, line_op_and_rest};
        let (op, rest) = line_op_and_rest(line_prefix)?;
        if rest.is_empty() {
            return None;
        }
        let (label, doc, params): (&str, &str, &[&str]) = match op {
            "dyn.call" => (
                "dyn.call %data, %vt, \"Trait\"[slot](%args...) : (T...) -> R",
                "Dispatches a trait method through vtable `%vt` at word index `slot`.",
                &["%data", "%vt", "\"Trait\"[slot](%args...)"],
            ),
            "dyn.slot_word" => (
                "dyn.slot_word %vt, \"Trait\"[slot] : index",
                "Reads a pointer-sized word (0 = size, 1 = align, 2+ = field offset) from `%vt`.",
                &["%vt", "\"Trait\"[slot]"],
            ),
            _ => return None,
        };
        let active = active_comma_index(rest).min(params.len().saturating_sub(1) as u32);
        Some(LspSignature {
            label: label.to_owned(),
            documentation: Some(doc.to_owned()),
            parameters: params.iter().map(|s| (*s).to_owned()).collect(),
            active_parameter: Some(active),
        })
    }

    fn inlay_hints(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        op: OpId,
        op_name: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspInlayHint>,
    ) {
        use crate::parser::ir::dialect::lsp::{LspInlayHint, LspInlayKind};
        let Some(slot) = slot_of(lsp.ctx, lsp.module, op) else {
            return;
        };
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
        let line = &rest[..line_end];
        let needle = format!("[{slot}]");
        let Some(rel) = line.find(&needle) else {
            return;
        };
        let offset = line_start + rel + needle.len();
        match op_name {
            "dyn.slot_word" => {
                let label = match slot {
                    0 => "/*size*/".to_owned(),
                    1 => "/*align*/".to_owned(),
                    _ => "/*offset*/".to_owned(),
                };
                out.push(LspInlayHint {
                    offset,
                    label,
                    kind: LspInlayKind::Parameter,
                    tooltip: Some(format!("vtable word slot {slot}")),
                });
            }
            "dyn.call" => {
                if let Some(tr) = lsp.op_attr_str(op, "trait") {
                    let targets = vtable_slot_targets(lsp.ctx, lsp.module, tr, slot);
                    if !targets.is_empty() && targets.len() <= 3 {
                        let joined = targets
                            .iter()
                            .map(|s| format!("@{s}"))
                            .collect::<Vec<_>>()
                            .join(" | ");
                        out.push(LspInlayHint {
                            offset,
                            label: format!("/*{joined}*/"),
                            kind: LspInlayKind::Parameter,
                            tooltip: Some(format!("known vtable target(s) for `{tr}` slot {slot}")),
                        });
                    }
                }
            }
            _ => {}
        }
    }
}
