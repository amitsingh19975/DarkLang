//! The `func` dialect — function definitions and calls.
//!
//! Shows the positional-symbol pattern: `func.call @f(%a, %b)` — the callee `@f`
//! is parsed as a symbol *before* the operand list (so the core's generic-`(`
//! rule never fires; the dialect owns its form).

mod ops;
mod type_infer;

use std::fmt;

use dark_lang_common::index::Index;

use crate::{
    lexer::tokens::IrTokenKind as T,
    parser::{
        cst::{
            dialect::{IrCstParser, Tail},
            grammar,
            parser::Parser,
        },
        dialect::{IrDialect, MatchRule, ParseContext},
        ir::{
            context::Context,
            dumper::{DumpItem, Writer},
            module::Module,
            op::Op,
        },
        op_flags::OpFlags,
    },
};

use ops::FuncOp;

#[derive(Debug, Default)]
pub struct FuncDialect;

impl IrDialect for FuncDialect {
    fn name(&self) -> &'static str {
        "func"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("func.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        ops::VALID_OPS
    }

    fn flags(&self, name: &str) -> OpFlags {
        FuncOp::parse(name).map_or(OpFlags::empty(), FuncOp::flags)
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn type_infer(&self, op_name: &str) -> Option<&dyn crate::parser::dialect::TypeInfer> {
        matches!(
            FuncOp::parse(op_name),
            Some(FuncOp::Call | FuncOp::CallIndirect | FuncOp::Ref)
        )
        .then_some(self)
    }

    /// Custom printing for the ops whose surface syntax the generic dumper can't
    /// reproduce. `func.call @c(%a, %b)` and `func.call_indirect %f(%a)` put the
    /// callee ahead of a parenthesised argument list; the rest (`func.ref`,
    /// `func.graph`) round-trip through the generic form, and `func.def` is
    /// printed by the core writer.
    fn dump(
        &self,
        writer: &mut Writer<'_>,
        ctx: &Context,
        module: &Module,
        item: DumpItem<'_>,
    ) -> Option<fmt::Result> {
        let DumpItem::Operation(op) = item else {
            return None;
        };
        match FuncOp::parse(module.get_string(op.op_name))? {
            FuncOp::Call | FuncOp::CallIndirect => Some(write_call(writer, ctx, module, op)),
            FuncOp::Closure => Some(write_closure(writer, ctx, module, op)),
            _ => None,
        }
    }
}

/// `func.closure (<params>) [-> <ret>] { <body> }` — params and return type come
/// from the op's `Callable` region.
fn write_closure(writer: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> fmt::Result {
    writer.write_str("func.closure (")?;
    if let Some(&region_id) = op.regions.first() {
        let region = module.region(region_id);
        for (index, param) in region.params.iter().enumerate() {
            if index != 0 {
                writer.write_str(", ")?;
            }
            writer.write_param(ctx, module, param)?;
        }
        writer.write_str(")")?;
        writer.write_type_list(ctx, module, " -> ", &region.ret)?;

        writer.write_str(" {\n")?;
        writer.indent();
        for &block in &region.blocks {
            writer.write_block(ctx, module, block)?;
        }
        writer.dedent();
        writer.pad()?;
        writer.write_str("}")?;
    } else {
        writer.write_str(")")?;
    }

    if op.attrs.is_valid() {
        writer.write_str(" ")?;
        writer.write_attrs(ctx, module, op.attrs)?;
    }
    Ok(())
}

/// `<name> <callee>(<args>) [attrs] [: <sig>]` — the callee is the first operand,
/// the remaining operands are the call arguments.
fn write_call(writer: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> fmt::Result {
    writer.write_str(module.get_string(op.op_name))?;
    writer.write_str(" ")?;

    let mut operands = op.operands.iter();
    if let Some(callee) = operands.next() {
        writer.write_operand(ctx, module, callee)?;
    }
    writer.write_str("(")?;
    for (index, arg) in operands.enumerate() {
        if index != 0 {
            writer.write_str(", ")?;
        }
        writer.write_operand(ctx, module, arg)?;
    }
    writer.write_str(")")?;

    if op.attrs.is_valid() {
        writer.write_str(" ")?;
        writer.write_attrs(ctx, module, op.attrs)?;
    }
    if let Some(signature) = &op.type_sig {
        writer.write_str(" : ")?;
        writer.write_type_signature(ctx, module, signature)?;
    }
    Ok(())
}

impl IrCstParser for FuncDialect {
    fn parse_op(&self, p: &mut Parser, op: &str, _ctx: ParseContext) -> bool {
        let Some(shape) = FuncOp::parse(op) else {
            p.emit_unknown_op(op, p.op_name_tok(), self.name(), self.valid_ops());
            return false;
        };

        match shape {
            // func.def [vis] @name(%a: !T, ...) -> !ret { ^entry: ... }
            FuncOp::Def => {
                grammar::opt_visibility(p);
                grammar::global_ref(p); // @name
                grammar::param_list(p); // (%a: !T, ...)
                if p.eat(T::Arrow) {
                    grammar::type_seq(p); // -> !ret  (or -> (!R1, !R2))
                }
                self.op_tail(p, Tail::ATTR_DICT | Tail::REGIONS);
            }
            // %r = func.call @callee(%a, %b) : (!T, !U) -> !V
            FuncOp::Call => {
                grammar::global_ref(p); // @callee — positional symbol, NOT an operand
                grammar::operand_list(p); // (%a, %b)
                self.op_tail(p, Tail::TYPE_SIG | Tail::ATTR_DICT);
            }
            // %r = func.call_indirect %f(%a) : (!T) -> !V
            FuncOp::CallIndirect => {
                grammar::value_id(p); // %f — the callee value
                grammar::operand_list(p);
                self.op_tail(p, Tail::TYPE_SIG | Tail::ATTR_DICT);
            }
            // %f = func.ref @foo : !fn<...>
            FuncOp::Ref => {
                grammar::global_ref(p); // @foo
                self.op_tail(p, Tail::TYPE_SIG | Tail::ATTR_DICT);
            }
            // %f = func.closure (%x: !i32) -> !i32 { ^entry: ... }  (anonymous)
            FuncOp::Closure => {
                grammar::param_list(p);
                if p.eat(T::Arrow) {
                    grammar::type_seq(p); // -> !ret  (or -> (!R1, !R2))
                }
                self.op_tail(p, Tail::ATTR_DICT | Tail::REGIONS);
            }
            // %r = func.graph { ^n1: ... ^n2: ... }  (dataflow region)
            FuncOp::Graph => {
                self.op_tail(p, Tail::ATTR_DICT | Tail::REGIONS);
            }
        }
        true
    }
}
