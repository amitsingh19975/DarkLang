//! The `func` dialect: functions, calls and returns. Functions and calls are symbols.
//!
//! ```text
//! func.func @add(%a: i32, %b: i32) -> i32 {       a definition: named parameters, a body
//!   %r = arith.addi %a, %b : i32
//!   func.return %r : i32
//! }
//! func.func private @ext(i32, f32) -> i32          a declaration: types only, no body
//! %r = func.call @add(%x, %y) : (i32, i32) -> i32
//! %f = func.constant @add : (i32, i32) -> i32      a function as a value
//! %r = func.call_indirect %f(%x, %y) : (i32, i32) -> i32
//! ```
//!
//! `func.func` defines the symbol `@name`, is isolated from above (it cannot use values of the
//! enclosing region) and carries its type in the `function_type` attribute. `func.call` names
//! its callee in the `callee` attribute, which symbol resolution checks (`E063`).

use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

mod convert;
mod cst_parser;
mod dump;
pub(crate) mod bindings;

mod mlir;

crate::define_dialect_ops!(
    FuncOp,
    crate::parser::ir::dialect::op_id::DialectKind::Func,
    "func",
    {
        FUNC => "func",
        CALL => "call",
        RETURN => "return",
        CONSTANT => "constant",
        CALL_INDIRECT => "call_indirect",
    }
);

#[derive(Debug, Default)]
pub struct FuncDialect;

mod vm;

impl IrDialect for FuncDialect {
    fn op_dialect_id(&self) -> u16 {
        FuncOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        FuncOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        FuncOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        vm::exec(frame, op)
    }

    fn mlir_op_attrs(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        attrs: &mut crate::parser::ir::mlir::MlirAttrs,
    ) -> Result<(), String> {
        mlir::attrs(ctx, module, op, attrs);
        Ok(())
    }

    fn mlir_ops(&self) -> &'static [&'static str] {
        &[
            "func.func",
            "func.call",
            "func.return",
            "func.constant",
            "func.call_indirect",
        ]
    }

    fn mlir_convert(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        mlir::convert(ctx, module, op, emit)
    }

    /// A call of a generic function is built as `gen.call` (`crates/mlir/shim/gen`), which `gen-specialize` turns into a call of an instance.
    fn mlir_name(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
    ) -> Option<&'static str> {
        use crate::parser::ir::{attr::AttrValue, symbols::SymbolUse};
        if module.get_string(module.op(op).name) != "func.call" {
            return None;
        }
        let attr = |id: crate::parser::ir::ids::OpId, key| match ctx.get_attr(module.op(id).attrs) {
            Some(AttrValue::Dict(items, _)) => items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v)),
            _ => None,
        };
        let Some(AttrValue::SymbolRef(path, _)) = attr(op, module.keys.callee) else {
            return None;
        };
        let use_ = SymbolUse {
            block: module.op(op).parent,
            op,
            path: path.iter().copied().collect(),
            at: dark_lang_common::lexer::token_buffer::TokenIndex::INVALID,
            ends: Default::default(),
        };
        let callee = module.symbols.resolve(module, &use_).ok()?;
        (module.ops.contains(callee) && attr(callee, module.keys.generics).is_some()).then_some("gen.call")
    }

    fn mlir_region_count(
        &self,
        _ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
    ) -> usize {
        // a declaration has an empty body in MLIR
        let regions = module.op(op).regions.len();
        if module.get_string(module.op(op).name) == "func.func" {
            regions.max(1)
        } else {
            regions
        }
    }

    fn name(&self) -> &'static str {
        "func"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("func.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "func.func",
            "func.call",
            "func.return",
            "func.constant",
            "func.call_indirect",
        ]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "func.func" => OpFlags::SYMBOL | OpFlags::ISOLATED_FROM_ABOVE,
            "func.call" | "func.call_indirect" => OpFlags::CALL,
            "func.constant" => OpFlags::PURE,
            "func.return" => OpFlags::TERMINATOR | OpFlags::RETURN | OpFlags::NORETURN,
            _ => OpFlags::empty(),
        }
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn as_verifier(&self) -> Option<&dyn crate::parser::verify::DialectVerify> {
        Some(self)
    }

    fn as_type_verifier(&self) -> Option<&dyn crate::parser::verify::TypeVerify> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        dump::dump(writer, ctx, module, item)
    }
}

impl crate::parser::verify::DialectVerify for FuncDialect {
    /// A `target` attribute that `target-eval` could not answer (it would have removed the
    /// function, or kept it) is a mistake in the attribute.
    fn verify(
        &self,
        cx: &crate::parser::verify::VerifyCx<'_>,
        ops: &[crate::parser::ir::ids::OpId],
    ) {
        use crate::parser::dialects::target::{answer_dict, report_query_error, target_attribute};
        for &op in ops {
            // The structure was checked before the target was settled, so a callee that cannot be
            // found now was removed for this target.
            if cx.module().get_string(cx.module().op(op).name) == "func.call" {
                self.check_callee_kept(cx, op);
            }
            // the panic strategy of a function: `abort` (a panic ends the call) is the only one there is
            if let Some(strategy) = self.panic_strategy(cx, op) {
                if strategy != "abort" {
                    crate::parser::verify::report_diag(
                        cx,
                        op,
                        crate::parser::verify::Severity::Error,
                        dark_lang_diagnostics::errors::diganostic_error::UnknownPanicStrategy::diag(
                            &strategy,
                        ),
                    );
                }
            }
            self.check_naked(cx, op);
            if let Some(dict) = target_attribute(cx.module(), cx.ctx(), op) {
                if let Err(error) = answer_dict(cx.module(), cx.ctx(), dict, &cx.module().target) {
                    report_query_error(cx, op, error);
                }
            }
        }
    }
}

impl FuncDialect {
    /// Verifies a `func.func` with `cc = "naked"`: it must be a definition (not an external declaration).
    fn check_naked(
        &self,
        cx: &crate::parser::verify::VerifyCx<'_>,
        op: crate::parser::ir::ids::OpId,
    ) {
        use crate::parser::ir::attr::AttrValue;
        use dark_lang_diagnostics::errors::diganostic_error::NakedFunctionBody;
        let (module, ctx) = (cx.module(), cx.ctx());
        let data = module.op(op);
        if module.get_string(data.name) != "func.func" {
            return;
        }
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs) else {
            return;
        };
        let key = module.attr_key("cc");
        let is_naked = items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v))
            .is_some_and(|v| match v {
                AttrValue::Str(s, _) => module.get_string(*s) == "naked",
                AttrValue::Id(i, _) => module.get_ident(*i) == "naked",
                _ => false,
            });
        if !is_naked {
            return;
        }
        let has_body = data
            .regions
            .iter()
            .any(|&r| !module.region(r).blocks.is_empty());
        if !has_body {
            crate::parser::verify::report_diag(
                cx,
                op,
                crate::parser::verify::Severity::Error,
                NakedFunctionBody::diag(
                    "a `naked` function must have a body (it cannot be a declaration)",
                ),
            );
        }
    }

    /// What a function's `panic` attribute says, if it has one.
    fn panic_strategy(
        &self,
        cx: &crate::parser::verify::VerifyCx<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Option<String> {
        use crate::parser::ir::attr::AttrValue;
        let (module, ctx) = (cx.module(), cx.ctx());
        if module.get_string(module.op(op).name) != "func.func" {
            return None;
        }
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) else {
            return None;
        };
        let key = module.attr_key("panic");
        let (_, value) = items.iter().find(|(k, _)| *k == key)?;
        match ctx.get_attr(*value)? {
            AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
            AttrValue::Id(i, _) => Some(module.get_ident(*i).to_owned()),
            other => Some(format!("{other:?}")),
        }
    }

    fn check_callee_kept(
        &self,
        cx: &crate::parser::verify::VerifyCx<'_>,
        call: crate::parser::ir::ids::OpId,
    ) {
        use crate::parser::ir::{attr::AttrValue, symbols::SymbolUse};
        let module = cx.module();
        let key = module.keys.callee;
        let Some(AttrValue::Dict(items, _)) = cx.ctx().get_attr(module.op(call).attrs) else {
            return;
        };
        let Some((_, value)) = items.iter().find(|(k, _)| *k == key) else {
            return;
        };
        let Some(AttrValue::SymbolRef(path, _)) = cx.ctx().get_attr(*value) else {
            return;
        };
        let use_ = SymbolUse {
            block: module.op(call).parent,
            op: call,
            path: path.iter().copied().collect(),
            at: dark_lang_common::lexer::token_buffer::TokenIndex::new(0),
            ends: Default::default(),
        };
        if module.symbols.resolve(module, &use_).is_err() && !module.is_extern(&use_.path) {
            let name: Vec<String> = path
                .iter()
                .map(|&id| format!("@{}", module.get_ident(id)))
                .collect();
            crate::parser::verify::report_diag(
                cx,
                call,
                crate::parser::verify::Severity::Error,
                dark_lang_diagnostics::errors::diganostic_error::CalleeRemoved::diag(
                    &name.join("::"),
                    &module.target.triple.llvm_string(),
                ),
            );
        }
    }
}

impl crate::parser::verify::TypeVerify for FuncDialect {
    /// A `func.return` returns what its function declares.
    fn verify_types(
        &self,
        cx: &crate::parser::verify::VerifyCx<'_>,
        ops: &[crate::parser::ir::ids::OpId],
    ) {
        let module = cx.module();
        let (ret, function_type) = (
            module.intern_string("func.return"),
            module.keys.function_type,
        );
        for &op in ops {
            if module.op(op).name == ret {
                crate::parser::verify::check_return_with(cx, op, function_type);
            }
        }
    }
}

impl crate::parser::ir::dialect::lsp::DialectLsp for FuncDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let doc = match op_name {
            "func.func" => "Defines or declares a function symbol (`@name`), isolated from enclosing SSA values.",
            "func.call" => "Direct call to a function symbol `@callee(%args...) : (in...) -> out...`.",
            "func.return" => "Returns values from the enclosing `func.func` (terminator).",
            "func.constant" => "Materializes a reference to function symbol `@name` as an SSA value.",
            "func.call_indirect" => "Indirect call through a function-typed SSA value `%fn(%args...)`.",
            _ => return None,
        };
        Some(doc.to_owned())
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{
            LspCompletionKind, push_matching_items, push_matching_snippets,
        };
        if !line_prefix.contains("func.func") {
            return;
        }
        let before = line_prefix[..line_prefix.len() - token.len()].trim_end();
        if before.ends_with("func.func") {
            push_matching_items(
                &[
                    ("public", "visible outside this module"),
                    ("private", "visible only within this module"),
                    ("nested", "visible to nested symbol tables"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
            return;
        }
        // Inside parameter attr dict `(%a: memref<...> { ... })` vs function `attributes { ... }`.
        if let Some(brace) = line_prefix.rfind('{') {
            if line_prefix[brace + 1..].contains('}') {
                return;
            }
            let pre_brace = line_prefix[..brace].trim_end();
            let in_parens = pre_brace.rfind('(').is_some_and(|lp| {
                pre_brace.rfind(')').is_none_or(|rp| rp < lp)
            });
            if in_parens {
                push_matching_items(
                    &[
                        ("own", "owned buffer parameter (lowers to llvm.noalias)"),
                        ("borrow", "shared read-only borrow (lowers to llvm.readonly, llvm.nocapture)"),
                        ("mut", "exclusive mutable borrow (lowers to llvm.noalias, llvm.nocapture)"),
                        ("out", "write-only output parameter (lowers to llvm.noalias, llvm.writeonly, llvm.nocapture)"),
                        ("noalias", "LLVM noalias pointer hint"),
                        ("nocapture", "LLVM captures(none) pointer hint"),
                        ("readonly", "LLVM readonly pointer hint"),
                        ("writeonly", "LLVM writeonly pointer hint"),
                        ("nonnull", "LLVM nonnull pointer hint"),
                        ("noundef", "LLVM noundef parameter hint"),
                        ("swiftself", "LLVM swiftself context pointer hint (dedicated callee-saved register under swiftcc)"),
                        ("lo", "an integer parameter's lowest value (bit pattern, with `hi` a range that wraps when lo > hi): LLVM `range`, and a check in the VM"),
                        ("hi", "an integer parameter's highest value (bit pattern)"),
                    ],
                    LspCompletionKind::Attribute,
                    token,
                    out,
                );
            } else if pre_brace.ends_with("attributes") || pre_brace.ends_with('#') {
                push_matching_items(
                    &[
                        ("noinline", "forbid inlining (maps to LLVM passthrough \"noinline\")"),
                        ("alwaysinline", "force inlining (maps to LLVM passthrough \"alwaysinline\")"),
                        ("inlinehint", "inline hint (raises inliner threshold; maps to LLVM passthrough \"inlinehint\")"),
                        ("inline", "force DIL inlining / inline hint (maps to LLVM passthrough \"inlinehint\")"),
                        ("cold", "mark function cold (maps to LLVM passthrough \"cold\")"),
                        ("nounwind", "function never unwinds (maps to LLVM passthrough \"nounwind\")"),
                        ("noreturn", "function never returns (maps to LLVM passthrough \"noreturn\")"),
                        ("pure", "pure function (maps to LLVM memory(none)/memory(read))"),
                        ("readonly", "reads memory only (maps to LLVM memory(read))"),
                        ("runtime", "host runtime function dispatched through entry cell"),
                        ("aarch64_pstate_sm_enabled", "ARM SME streaming SVE mode enabled on entry and exit"),
                        ("aarch64_pstate_sm_body", "ARM SME locally switches to streaming SVE mode for function body"),
                        ("aarch64_new_za", "ARM SME allocates fresh ZA matrix tile state on entry"),
                        ("aarch64_in_za", "ARM SME reads caller's live ZA matrix tile state"),
                        ("aarch64_out_za", "ARM SME returns result in ZA matrix tile state"),
                        ("aarch64_inout_za", "ARM SME reads and updates caller's live ZA matrix tile state"),
                        ("aarch64_preserves_za", "ARM SME preserves caller's ZA matrix tile state"),
                    ],
                    LspCompletionKind::Attribute,
                    token,
                    out,
                );
                push_matching_snippets(
                    &[
                        ("memory", "memory = \"${1|none,read|}\"", "memory effect summary (maps to LLVM memory(...))"),
                        ("target", "target = {${1:arch} = \"${2:aarch64}\"}", "compile-time target predicate"),
                    ],
                    LspCompletionKind::Attribute,
                    token,
                    out,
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
        use crate::parser::ir::dialect::lsp::{
            LspSignature, active_comma_index, line_op_and_rest,
        };
        let (op, rest) = line_op_and_rest(line_prefix)?;
        let (label, params): (&str, &[&str]) = match op {
            "func.call_indirect" => (
                "func.call_indirect %callee(%args...) : (in...) -> out...",
                &["%callee", "%args..."],
            ),
            _ => return None,
        };
        if rest.is_empty() {
            return None;
        }
        let active = active_comma_index(rest).min(params.len().saturating_sub(1) as u32);
        Some(LspSignature {
            label: label.to_owned(),
            documentation: None,
            parameters: params.iter().map(|s| (*s).to_owned()).collect(),
            active_parameter: Some(active),
        })
    }
}
