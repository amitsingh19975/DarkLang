//! The types of the `ptr` ops, checked on IR however it was made.

use dark_lang_diagnostics::errors::diganostic_error::{NotLoadable, OperandTypeMismatch, ResultTypeMismatch, UnexpectedOperandCount};

use crate::parser::{
    ir::{
        ids::{OpId, TypeId},
        types::{Dim, Type},
    },
    verify::{Finding, TypeEnv, TypeVerify},
};

use super::PtrDialect;

impl TypeVerify for PtrDialect {
    fn checks_op(&self, name: &str) -> bool {
        super::OPS.contains(&name)
    }

    /// An address operand is a `ptr`, a count or an offset an `index`; what is loaded, stored or
    /// stepped over has a size; `to_int` takes a `ptr` and `from_int` gives one.
    fn type_findings(&self, env: &TypeEnv<'_>, op: OpId, out: &mut Vec<Finding>) {
        let module = env.module;
        let data = module.op(op);
        let name = module.get_string(data.name);
        let ty = |i: usize| data.operands.get(i).map(|u| env.ty(u.value));
        let kind = |t| env.ctx.get_type(t);
        let (is_ptr, is_index) = (|t| matches!(kind(t), Some(Type::Ptr)), |t| matches!(kind(t), Some(Type::Index)));
        let unfit = |t| !super::convert::sized(kind(t));
        let mut push = |diag| out.push(Finding { op, diag });
        let label = |i: usize| crate::parser::utils::operand_label(module, data.operands[i].value, i);
        let want_ptr = |i: usize, push: &mut dyn FnMut(_)| {
            if let Some(t) = ty(i) {
                if !is_ptr(t) {
                    push(OperandTypeMismatch::diag(&label(i), name, "ptr", &env.show(t)));
                }
            }
        };
        let result = data.results.first().map(|(v, _)| env.ty(*v));
        match name {
            "ptr.null" => {
                if let Some(r) = result.filter(|&r| !is_ptr(r)) {
                    push(ResultTypeMismatch::diag(0, name, "ptr", &env.show(r)));
                }
            }
            "ptr.load" => {
                want_ptr(0, &mut push);
                if let Some(r) = result.filter(|&r| unfit(r)) {
                    push(NotLoadable::diag(&env.show(r)));
                }
            }
            "ptr.store" => {
                want_ptr(1, &mut push);
                if let Some(v) = ty(0).filter(|&v| unfit(v)) {
                    push(NotLoadable::diag(&env.show(v)));
                }
            }
            "ptr.offset" => {
                want_ptr(0, &mut push);
                if let Some(n) = ty(1).filter(|&n| !is_index(n)) {
                    push(OperandTypeMismatch::diag(&label(1), name, "index", &env.show(n)));
                }
                if let Some(r) = result.filter(|&r| !is_ptr(r)) {
                    push(ResultTypeMismatch::diag(0, name, "ptr", &env.show(r)));
                }
            }
            "ptr.alloca" | "ptr.alloc" => {
                if let Some(n) = ty(0).filter(|&n| !is_index(n)) {
                    push(OperandTypeMismatch::diag(&label(0), name, "index", &env.show(n)));
                }
                if let Some(r) = result.filter(|&r| !is_ptr(r)) {
                    push(ResultTypeMismatch::diag(0, name, "ptr", &env.show(r)));
                }
            }
            "ptr.free" => want_ptr(0, &mut push),
            "ptr.to_int" => {
                want_ptr(0, &mut push);
                if let Some(r) = result.filter(|&r| !matches!(kind(r), Some(Type::Integer(_) | Type::Index))) {
                    push(ResultTypeMismatch::diag(0, name, "an integer type", &env.show(r)));
                }
            }
            "ptr.from_int" => {
                if let Some(t) = ty(0).filter(|&t| !matches!(kind(t), Some(Type::Integer(_) | Type::Index))) {
                    push(OperandTypeMismatch::diag(&label(0), name, "an integer type", &env.show(t)));
                }
                if let Some(r) = result.filter(|&r| !is_ptr(r)) {
                    push(ResultTypeMismatch::diag(0, name, "ptr", &env.show(r)));
                }
            }
            "ptr.from_memref" => {
                if let Some(t) = ty(0).filter(|&t| !matches!(kind(t), Some(Type::Memref { .. }))) {
                    push(OperandTypeMismatch::diag(&label(0), name, "a memref", &env.show(t)));
                }
                if let Some(r) = result.filter(|&r| !is_ptr(r)) {
                    push(ResultTypeMismatch::diag(0, name, "ptr", &env.show(r)));
                }
            }
            "ptr.to_memref" => {
                want_ptr(0, &mut push);
                let dynamic = match result.and_then(kind) {
                    Some(Type::Memref { dims, .. }) => Some(dims.iter().filter(|d| matches!(d, Dim::Dynamic)).count()),
                    Some(_) => {
                        push(ResultTypeMismatch::diag(0, name, "a memref", &env.show(result.unwrap_or(TypeId::POISON))));
                        None
                    }
                    None => None,
                };
                if let Some(n) = dynamic.filter(|&n| n + 1 != data.operands.len()) {
                    push(UnexpectedOperandCount::diag(name, &format!("{} (the address and one index per `?`)", n + 1), data.operands.len()));
                }
                for i in 1..data.operands.len() {
                    if let Some(t) = ty(i).filter(|&t| !is_index(t)) {
                        push(OperandTypeMismatch::diag(&label(i), name, "index", &env.show(t)));
                    }
                }
            }
            _ => {}
        }
    }
}
