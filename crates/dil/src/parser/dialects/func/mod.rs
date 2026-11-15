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

pub(crate) mod closure;
mod convert;
mod cst_parser;
mod dump;
pub(crate) mod instantiate;

mod mlir;

#[derive(Debug, Default)]
pub struct FuncDialect;

mod vm;

impl IrDialect for FuncDialect {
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

    // closures are lowered to what MLIR has (`closure.rs`)
    fn mlir_ops(&self) -> &'static [&'static str] {
        self.backend_ops()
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
            "func.closure",
            "func.call_closure",
        ]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "func.func" => OpFlags::SYMBOL | OpFlags::ISOLATED_FROM_ABOVE,
            "func.call" | "func.call_indirect" | "func.call_closure" => OpFlags::CALL,
            "func.constant" => OpFlags::PURE,
            // the captures are read when it is made, and the room for them is the frame's
            "func.closure" => OpFlags::empty(),
            "func.return" => OpFlags::TERMINATOR | OpFlags::RETURN | OpFlags::NORETURN,
            _ => OpFlags::empty(),
        }
    }

    fn lowers_to(&self) -> &'static [&'static str] {
        &["llvm"]
    }

    /// Only the closures are lowered; the other ops are the backend's.
    fn backend_ops(&self) -> &'static [&'static str] {
        &[
            "func.func",
            "func.call",
            "func.return",
            "func.constant",
            "func.call_indirect",
        ]
    }

    fn lowering_patterns(
        &self,
        to: &str,
        patterns: &mut crate::parser::rewrite::PatternSet,
    ) -> bool {
        if to != "llvm" {
            return false;
        }
        closure::patterns(patterns);
        true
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
            if let Some(dict) = target_attribute(cx.module(), cx.ctx(), op) {
                if let Err(error) = answer_dict(cx.module(), cx.ctx(), dict, &cx.module().target) {
                    report_query_error(cx, op, error);
                }
            }
        }
    }
}

impl FuncDialect {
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
        // a generic function used with real types: each unbound parameter's uses are checked now
        instantiate::verify_instantiations(cx, ops);
        // and what a universal parameter is used as has to be possible for one type
        instantiate::verify_definitions(cx, ops);
    }
}
