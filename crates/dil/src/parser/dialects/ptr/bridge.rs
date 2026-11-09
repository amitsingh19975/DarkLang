//! `ptr.to_memref %p, %n : ptr to memref<?xi32>`: the one `ptr` op a format cannot say, because the
//! number of operands after the address is the number of `?` in the result type.

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::{
    OperandTypeMismatch, ResultTypeMismatch, TypeMismatch, UnexpectedOperandCount,
};

use crate::{
    lexer::tokens::IrTokenKind::Colon,
    parser::{
        convert::dialect::{ConvertResult, IrConverter, OpConv},
        cst::{
            dialect::{CstParserResult, IrCstParser},
            node::NodeKind,
            parser::Parser,
        },
        dialects::shaped::{op_uses, uses_of},
        ir::{
            context::Context,
            dumper::{DumpItem, Writer},
            ids::{OpId, TypeId},
            module::Module,
            types::{Dim, Type},
        },
        verify::{Finding, TypeEnv, TypeVerify},
    },
};

use super::PtrDialect;

const NAME: &str = "ptr.to_memref";

fn dynamic_dims(dims: &[Dim]) -> usize {
    dims.iter().filter(|d| matches!(d, Dim::Dynamic)).count()
}

pub(super) fn parse(p: &mut Parser) -> CstParserResult {
    p.operands();
    p.opt_attr_dict();
    let m = p.start();
    if p.expect(Colon) {
        p.ty();
        p.expect_kw("to");
        p.ty();
    }
    m.complete(p, NodeKind::CastTypeSig);
    CstParserResult::Success
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>) -> ConvertResult {
    let ptr = cx.intern_type(Type::Ptr);
    let index = cx.intern_type(Type::Index);
    let at = cx.at();
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let uses = match cx.find(NodeKind::OperandList) {
        Some(list) => uses_of(cx, list),
        None => op_uses(cx),
    };
    let Some(sign) = cx.find(NodeKind::CastTypeSig) else {
        return ConvertResult::Success;
    };
    let tys: Vec<TypeId> = cx.children(sign).into_iter().map(|n| cx.ty(n)).collect();
    let [src, dst] = tys.as_slice() else {
        return ConvertResult::Success;
    };
    let (src, dst) = (*src, *dst);

    // the address, then one index per dynamic dimension
    let dynamic = match cx.type_of(dst) {
        Some(Type::Memref { dims, .. }) => dynamic_dims(&dims),
        _ => 0,
    };
    if uses.len() != 1 + dynamic {
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                NAME,
                &format!("{} (the address and one index per `?`)", 1 + dynamic),
                uses.len(),
            ),
        );
    } else {
        cx.operand(uses[0], Some(src));
        for &u in &uses[1..] {
            cx.operand(u, Some(index));
        }
    }
    if cx.type_of(src) != Some(Type::Ptr) {
        let found = cx.type_string(src);
        cx.error(
            at,
            OperandTypeMismatch::diag("the operand", NAME, "ptr", &found),
        );
    }
    if !matches!(cx.type_of(dst), Some(Type::Memref { .. })) {
        let found = cx.type_string(dst);
        cx.error(
            at,
            TypeMismatch::diag("the result", NAME, &found, "a memref"),
        );
    }
    let _ = ptr;
    cx.results(&[dst]);
    ConvertResult::Success
}

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    item: DumpItem<'_>,
) -> Option<fmt::Result> {
    let DumpItem::Operation(op) = item else {
        return None;
    };
    if module.get_string(op.name) != NAME || op.operands.is_empty() || op.results.len() != 1 {
        return None;
    }
    Some((|| {
        w.write_str(NAME)?;
        w.write_str(" ")?;
        w.write_uses(module, &op.operands)?;
        w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
        w.write_str(" : ")?;
        w.write_type(ctx, module, module.value(op.operands[0].value).ty)?;
        w.write_str(" to ")?;
        w.write_type(ctx, module, module.value(op.results[0].0).ty)
    })())
}

impl TypeVerify for PtrDialect {
    fn checks_op(&self, name: &str) -> bool {
        name == NAME || ACCESSES.contains(&name)
    }

    /// The address is a `ptr`, the result a `memref`, and there is an `index` for each `?`.
    fn type_findings(&self, env: &TypeEnv<'_>, op: OpId, out: &mut Vec<Finding>) {
        let module = env.module;
        let data = module.op(op);
        if ACCESSES.contains(&module.get_string(data.name)) {
            alignment(env, op, out);
            return;
        }
        let kind = |t| env.ctx.get_type(t);
        let mut push = |diag| out.push(Finding { op, diag });
        let label =
            |i: usize| crate::parser::utils::operand_label(module, data.operands[i].value, i);
        if let Some(first) = data.operands.first() {
            let t = env.ty(first.value);
            if !matches!(kind(t), Some(Type::Ptr)) {
                push(OperandTypeMismatch::diag(
                    &label(0),
                    NAME,
                    "ptr",
                    &env.show(t),
                ));
            }
        }
        let result = data.results.first().map(|(v, _)| env.ty(*v));
        match result.and_then(kind) {
            Some(Type::Memref { dims, .. }) => {
                let want = 1 + dynamic_dims(dims);
                if want != data.operands.len() {
                    push(UnexpectedOperandCount::diag(
                        NAME,
                        &format!("{want} (the address and one index per `?`)"),
                        data.operands.len(),
                    ));
                }
            }
            Some(_) => {
                push(ResultTypeMismatch::diag(
                    0,
                    NAME,
                    "a memref",
                    &env.show(result.unwrap_or(TypeId::POISON)),
                ));
            }
            None => {}
        }
        for i in 1..data.operands.len() {
            let t = env.ty(data.operands[i].value);
            if !matches!(kind(t), Some(Type::Index)) {
                push(OperandTypeMismatch::diag(
                    &label(i),
                    NAME,
                    "index",
                    &env.show(t),
                ));
            }
        }
    }
}

impl IrCstParser for PtrDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match super::specs::find(name) {
            Some(spec) => crate::parser::declarative::parse(p, spec),
            None if name == NAME => parse(p),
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
            None if name == NAME => convert(cx),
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
    use dark_lang_diagnostics::errors::diganostic_error::BadAlignment;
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
