//! The types a call of a generic function gives its parameters, which `specialize` makes an instance for.

use crate::parser::ir::{
    attr::AttrValue,
    ids::OpId,
    types::{Binding, Bindings, GenericVar, Type, unify},
};

/// The types the parameters of `callee` are given at `call`: written (`@f<i32>`), else what the
/// types at the call say. None when they disagree with the signature (the call check says so).
/// A parameter nothing determines is left unbound.
pub(crate) fn bindings_for_call(
    module: &crate::parser::ir::module::Module,
    ctx: &crate::parser::ir::context::Context,
    call: OpId,
    callee: OpId,
) -> Option<Bindings> {
    let key = |name: &str| module.attr_key(name);
    let (bindings_key, function_key) = (key("bindings"), key("function_type"));
    let attr = |op: OpId, wanted| -> Option<&AttrValue> {
        let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
            return None;
        };
        items
            .iter()
            .find(|(k, _)| *k == wanted)
            .and_then(|(_, v)| ctx.get_attr(*v))
    };
    let var = |i: usize| GenericVar { index: i as u32 };
    let mut bindings = Bindings::new();
    if let Some(AttrValue::List(args, _)) = attr(call, bindings_key) {
        for (i, arg) in args.iter().enumerate() {
            if let AttrValue::Type(ty, _) = arg {
                bindings.insert(var(i), Binding::Type(*ty));
            }
        }
    }
    let Some(AttrValue::Type(fty, _)) = attr(callee, function_key) else {
        return None;
    };
    let Some(Type::Func(sig)) = ctx.get_type(*fty) else {
        return None;
    };
    let data = module.op(call);
    let given_in = data.operands.iter().map(|u| module.value(u.value).ty);
    let given_out = data.results.iter().map(|(v, _)| module.value(*v).ty);
    let mut consistent = true;
    for (pattern, actual) in sig
        .inputs
        .iter()
        .zip(given_in)
        .chain(sig.outputs.iter().zip(given_out))
    {
        consistent &= unify(ctx, *pattern, actual, &mut bindings);
    }
    consistent.then_some(bindings)
}
