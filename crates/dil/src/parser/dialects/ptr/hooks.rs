//! What the `ptr` dialect says by hand, beside its declarative tables (`specs.rs`): the parsing and conversion of the ops a format cannot say, and the
//! alignment check of the accesses.

use dark_lang_diagnostics::errors::diganostic_error::BadAlignment;

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::{
        dialect::{CstParserResult, IrCstParser},
        parser::Parser,
    },
    ir::ids::OpId,
    verify::{Finding, TypeEnv, TypeVerify},
};

use super::PtrDialect;

impl TypeVerify for PtrDialect {
    fn checks_op(&self, name: &str) -> bool {
        ACCESSES.contains(&name)
    }

    fn type_findings(&self, env: &TypeEnv<'_>, op: OpId, out: &mut Vec<Finding>) {
        alignment(env, op, out);
    }
}

impl IrCstParser for PtrDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match super::specs::find(name) {
            Some(spec) => crate::parser::declarative::parse(p, spec),
            None if name == super::field::NAME => super::field::parse(p),
            None if name == super::static_data::GLOBAL => super::static_data::parse_global(p),
            None if name == super::static_data::ADDRESS => super::static_data::parse_address(p),
            None => CstParserResult::Skip,
        }
    }
}

impl IrConverter for PtrDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match super::specs::find(name) {
            Some(spec) => {
                crate::parser::declarative::convert(cx, spec);
                ConvertResult::Success
            }
            None if name == super::field::NAME => super::field::convert(cx),
            None if name == super::static_data::GLOBAL => super::static_data::convert_global(cx),
            None if name == super::static_data::ADDRESS => super::static_data::convert_address(cx),
            None => ConvertResult::Skip,
        }
    }
}

/// The ops that read or write memory at an address: each may say how that address is aligned.
const ACCESSES: &[&str] = &["ptr.load", "ptr.store", "ptr.atomic_rmw", "ptr.atomic_cas"];

/// `{align = N}`: a power of two; an atomic access is aligned at least as the type is.
fn alignment(env: &TypeEnv<'_>, op: OpId, out: &mut Vec<Finding>) {
    use crate::parser::{ir::attr::AttrValue, rewrite::Matchers};
    let module = env.module;
    let data = module.op(op);
    let name = module.get_string(data.name);
    let Some(AttrValue::Int(id, _)) = Matchers::new(module, env.ctx).attr(op, "align") else {
        return;
    };
    let given = module.get_int(*id).and_then(|n| u64::try_from(n).ok());
    let mut push = |why: &str| {
        out.push(Finding {
            op,
            diag: BadAlignment::diag(name, why),
        })
    };
    let Some(n) = given.filter(|n| n.is_power_of_two()) else {
        push("a power of two, at least 1");
        return;
    };
    // the type the access works on
    let accessed = match name {
        "ptr.store" => data.operands.first().map(|u| env.ty(u.value)),
        _ => data.results.first().map(|(v, _)| env.ty(*v)),
    };
    let natural = accessed
        .and_then(|t| crate::parser::ir::layout::layout_of(module, env.ctx, t))
        .map(|l| l.align);
    if name.starts_with("ptr.atomic") && natural.is_some_and(|a| n < a) {
        push("an atomic access is aligned at least as its type is");
    }
}
