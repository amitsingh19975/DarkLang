//! The types of the `any` ops, checked on IR however it was made.

use dark_lang_diagnostics::errors::diganostic_error::{NotBoxable, OperandTypeMismatch, ResultTypeMismatch};

use crate::parser::{
    ir::{ids::OpId, types::Type},
    verify::{Finding, TypeEnv, TypeVerify},
};

use super::AnyDialect;

impl TypeVerify for AnyDialect {
    fn checks_op(&self, name: &str) -> bool {
        matches!(name, "any.make" | "any.is" | "any.extract")
    }

    /// `any.make` takes a value of a sized type and gives an `any`; `any.is` and `any.extract` take
    /// an `any`; `any.is` gives an `i1` and `any.extract` the type it names.
    fn type_findings(&self, env: &TypeEnv<'_>, op: OpId, out: &mut Vec<Finding>) {
        let module = env.module;
        let data = module.op(op);
        let name = module.get_string(data.name);
        let (Some(operand), Some((result, _))) = (data.operands.first(), data.results.first()) else { return };
        let (have, gave) = (env.ty(operand.value), env.ty(*result));
        let is_any = |ty| matches!(env.ctx.get_type(ty), Some(Type::Any));
        let unfit = |ty| matches!(env.ctx.get_type(ty), Some(Type::Any | Type::Func(_) | Type::Pending | Type::Poison));
        let label = crate::parser::utils::operand_label(module, operand.value, 0);
        let mut push = |diag| out.push(Finding { op, diag });
        if name == "any.make" {
            if unfit(have) {
                push(NotBoxable::diag(&env.show(have)));
            }
            if !is_any(gave) {
                push(ResultTypeMismatch::diag(0, name, "any", &env.show(gave)));
            }
        } else {
            if !is_any(have) {
                push(OperandTypeMismatch::diag(&label, name, "any", &env.show(have)));
            }
            if name == "any.extract" && unfit(gave) {
                push(NotBoxable::diag(&env.show(gave)));
            }
            if name == "any.is" && !matches!(env.ctx.get_type(gave), Some(Type::Integer(1))) {
                push(ResultTypeMismatch::diag(0, name, "i1", &env.show(gave)));
            }
        }
    }
}
