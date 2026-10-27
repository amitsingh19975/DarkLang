//! Checking a generic function where it is instantiated.
//!
//! A parameter written without a bound (`<T>`) is universal, as in a C++ template: every use of
//! it is accepted where the function is written, because nothing is known about it yet. The uses
//! are checked here, at each call, with `T` replaced by the type it was given there. A parameter
//! with a bound (`<T: integer>`) is checked once, where the function is written, against its
//! bound, and the call only has to satisfy the bound.

use ahash::AHashSet;
use dark_lang_diagnostics::errors::diganostic_error::{ConflictingNeeds, InstantiationFails};

use crate::parser::{
    ir::{
        attr::AttrValue,
        dumper::generic_param_name,
        ids::OpId,
        symbols::SymbolUse,
        traits::{UNIVERSAL, declared_constraint},
        types::{Binding, Bindings, GenericVar, Type, unify},
    },
    pass::PassLoc,
    verify::{Finding, TypeEnv, VerifyCx, op_findings},
};

/// How many failing uses one report shows.
const SHOWN: usize = 3;

/// Checks every instantiation of a generic function made by the `func.call`s among `ops`: once
/// for each distinct callee and set of types, at the first call that makes it.
pub(super) fn verify_instantiations(cx: &VerifyCx<'_>, ops: &[OpId]) {
    let (module, ctx) = (cx.module(), cx.ctx());
    let mut done: AHashSet<(OpId, Bindings)> = AHashSet::new();
    let key = |name: &str| module.intern_string(name);
    let (callee_key, bindings_key, generics_key, function_key) = (key("callee"), key("bindings"), key("generics"), key("function_type"));
    let attr = |op: OpId, wanted| -> Option<&AttrValue> {
        let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else { return None };
        items.iter().find(|(k, _)| *k == wanted).and_then(|(_, v)| ctx.get_attr(*v))
    };

    for &call in ops {
        if module.get_string(module.op(call).name) != "func.call" {
            continue;
        }
        let Some(AttrValue::SymbolRef(path, _)) = attr(call, callee_key) else { continue };
        let use_ = SymbolUse {
            block: module.op(call).parent,
            op: call,
            path: path.iter().copied().collect(),
            at: dark_lang_common::lexer::token_buffer::TokenIndex::INVALID,
            ends: Default::default(),
        };
        let Ok(callee) = module.symbols.resolve(module, &use_) else { continue };
        if !module.ops.contains(callee) || module.get_string(module.op(callee).name) != "func.func" {
            continue;
        }
        // only a parameter with no bound is checked here
        let Some(AttrValue::List(params, _)) = attr(callee, generics_key) else { continue };
        let universal: Vec<usize> = (0..params.len())
            .filter(|&i| declared_constraint(module, ctx, GenericVar { owner: callee, index: i as u32 }).as_deref() == Some(UNIVERSAL))
            .collect();
        if universal.is_empty() {
            continue;
        }

        // the types the parameters were given: written (`@f<i32>`), else what the call's types say
        let var = |i: usize| GenericVar { owner: callee, index: i as u32 };
        let mut bindings = Bindings::new();
        if let Some(AttrValue::List(args, _)) = attr(call, bindings_key) {
            for (i, arg) in args.iter().enumerate() {
                if let AttrValue::Type(ty, _) = arg {
                    bindings.insert(var(i), Binding::Type(*ty));
                }
            }
        }
        let Some(AttrValue::Type(fty, _)) = attr(callee, function_key) else { continue };
        let Some(Type::Func(sig)) = ctx.get_type(*fty) else { continue };
        let data = module.op(call);
        let given_in = data.operands.iter().map(|u| module.value(u.value).ty);
        let given_out = data.results.iter().map(|(v, _)| module.value(*v).ty);
        let mut consistent = true;
        for (pattern, actual) in sig.inputs.iter().zip(given_in).chain(sig.outputs.iter().zip(given_out)) {
            consistent &= unify(ctx, *pattern, actual, &mut bindings);
        }
        if !consistent || !universal.iter().all(|&i| matches!(bindings.get(var(i)), Some(Binding::Type(_)))) {
            continue; // a mismatch is reported by the call check; an unbound parameter too
        }
        if !done.insert((callee, bindings.clone())) {
            continue;
        }

        let env = TypeEnv::new(module, ctx, Some(&bindings));
        let mut found: Vec<Finding> = Vec::new();
        for op in crate::parser::ir::walk::ops_under(module, callee) {
            op_findings(&env, op, &mut found);
        }
        if found.is_empty() {
            continue;
        }

        let name: String = path.iter().map(|&id| format!("@{}", module.get_ident(id))).collect::<Vec<_>>().join("::");
        let given = universal
            .iter()
            .filter_map(|&i| match bindings.get(var(i)) {
                Some(Binding::Type(ty)) => Some(format!("{} = {}", generic_param_name(ctx, module, var(i)).unwrap_or("T"), env.show(ty))),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(", ");
        // one label per op: two operands of one op say the same thing
        let mut seen: AHashSet<OpId> = AHashSet::new();
        found.retain(|f| seen.insert(f.op));
        let more = found.len().saturating_sub(SHOWN);
        cx.diagnostics().error_with(call, InstantiationFails::diag(&name, &given), |b| {
            let mut b = b;
            for f in found.into_iter().take(SHOWN) {
                b = b.found_at_loc(PassLoc::Op(f.op), f.diag.message);
            }
            if more > 0 {
                b = b.note(format!("and {more} more use(s) in the body"));
            }
            b
        });
    }
}

// MARK: What a universal parameter is used as

/// Whether `op` is in an arm of a `type.if` between it and `boundary`: such an arm only runs for
/// the types it selects, so what it asks of the parameter is not asked of every type.
fn inside_type_guard(module: &crate::parser::ir::module::Module, op: OpId, boundary: OpId) -> bool {
    let mut block = module.op(op).parent;
    while block.is_valid() {
        let owner = module.region(module.block(block).parent).parent;
        if owner == boundary {
            return false;
        }
        if module.get_string(module.op(owner).name) == "type.if" {
            return true;
        }
        block = module.op(owner).parent;
    }
    false
}

/// A universal parameter stands for one type, so what the body asks of it has to be satisfiable
/// by one type: `arith.addi` wants an integer and `arith.addf` a float, and nothing is both. Reported
/// where the function is written, not at some later call, unless the uses are in different arms of a
/// `type.if`.
pub(super) fn verify_definitions(cx: &VerifyCx<'_>, ops: &[OpId]) {
    let (module, ctx) = (cx.module(), cx.ctx());
    let generics_key = module.intern_string("generics");
    for &func in ops {
        if module.get_string(module.op(func).name) != "func.func" {
            continue;
        }
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) else { continue };
        let Some((_, list)) = items.iter().find(|(k, _)| *k == generics_key) else { continue };
        let Some(AttrValue::List(params, _)) = ctx.get_attr(*list) else { continue };
        let any_universal = (0..params.len())
            .any(|i| declared_constraint(module, ctx, GenericVar { owner: func, index: i as u32 }).as_deref() == Some(UNIVERSAL));
        if !any_universal {
            continue;
        }

        let env = TypeEnv::new(module, ctx, None);
        env.collect_needs();
        let mut ignored = Vec::new();
        for op in crate::parser::ir::walk::ops_under(module, func) {
            if !inside_type_guard(module, op, func) {
                op_findings(&env, op, &mut ignored);
            }
        }
        let needs = env.take_needs();

        let mut reported: AHashSet<GenericVar> = AHashSet::new();
        for (i, need) in needs.iter().enumerate() {
            if reported.contains(&need.var) {
                continue;
            }
            let clash = needs[..i].iter().find(|earlier| {
                earlier.var == need.var
                    && (earlier.kinds & need.kinds == 0 || matches!((earlier.exact, need.exact), (Some(a), Some(b)) if a != b))
            });
            let Some(earlier) = clash else { continue };
            reported.insert(need.var);
            let name = generic_param_name(ctx, module, need.var).unwrap_or("T");
            let (first, second) = (earlier.word, need.word);
            let first_op = earlier.op;
            cx.diagnostics().error_with(need.op, ConflictingNeeds::diag(name, first, second), |b| {
                b.expected_at_loc(PassLoc::Op(first_op), format!("needs {first}, here"))
            });
        }
    }
}
