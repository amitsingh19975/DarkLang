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
    dialects::typedef::guard::in_unselected_arm,
    ir::{
        attr::AttrValue,
        dumper::generic_param_name,
        ids::OpId,
        symbols::SymbolUse,
        traits::{UNIVERSAL, declared_constraint},
        types::{Binding, Bindings, GenericVar, Type, unify},
    },
    pass::PassLoc,
    verify::{Finding, Need, TypeEnv, VerifyCx, op_findings},
};

/// How many failing uses one report shows.
const SHOWN: usize = 3;

/// Checks every instantiation of a generic function made by the `func.call`s among `ops`: once
/// for each distinct callee and set of types, at the first call that makes it.
pub(super) fn verify_instantiations(cx: &VerifyCx<'_>, ops: &[OpId]) {
    let (module, ctx) = (cx.module(), cx.ctx());
    let mut done: AHashSet<(OpId, Bindings)> = AHashSet::new();
    let key = |name: &str| module.attr_key(name);
    let (callee_key, generics_key) = (key("callee"), key("generics"));
    let attr = |op: OpId, wanted| -> Option<&AttrValue> {
        let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
            return None;
        };
        items
            .iter()
            .find(|(k, _)| *k == wanted)
            .and_then(|(_, v)| ctx.get_attr(*v))
    };

    let call_name = module.intern_string("func.call");
    for &call in ops {
        if module.op(call).name != call_name {
            continue;
        }
        let Some(AttrValue::SymbolRef(path, _)) = attr(call, callee_key) else {
            continue;
        };
        let use_ = SymbolUse {
            block: module.op(call).parent,
            op: call,
            path: path.iter().copied().collect(),
            at: dark_lang_common::lexer::token_buffer::TokenIndex::INVALID,
            ends: Default::default(),
        };
        let Ok(callee) = module.symbols.resolve(module, &use_) else {
            continue;
        };
        if !module.ops.contains(callee) || module.get_string(module.op(callee).name) != "func.func"
        {
            continue;
        }
        // only a parameter with no bound is checked here
        let Some(AttrValue::List(params, _)) = attr(callee, generics_key) else {
            continue;
        };
        let universal: Vec<usize> = (0..params.len())
            .filter(|&i| {
                declared_constraint(
                    module,
                    ctx,
                    GenericVar {
                        owner: callee,
                        index: i as u32,
                    },
                )
                .as_deref()
                    == Some(UNIVERSAL)
            })
            .collect();
        if universal.is_empty() {
            continue;
        }

        // the types the parameters were given: written (`@f<i32>`), else what the call's types say
        let var = |i: usize| GenericVar {
            owner: callee,
            index: i as u32,
        };
        let Some(bindings) = bindings_for_call(module, ctx, call, callee) else {
            continue;
        };
        if !universal
            .iter()
            .all(|&i| matches!(bindings.get(var(i)), Some(Binding::Type(_))))
        {
            continue; // an unbound parameter is reported by the call check
        }
        if !done.insert((callee, bindings.clone())) {
            continue;
        }

        let env = TypeEnv::new(module, ctx, Some(&bindings));
        let mut found: Vec<Finding> = Vec::new();
        for op in crate::parser::ir::walk::ops_under(module, callee) {
            // an arm of a `type.if` these types do not select does not run for them
            if in_unselected_arm(module, ctx, op, &bindings) {
                continue;
            }
            op_findings(&env, op, &mut found);
        }
        if found.is_empty() {
            continue;
        }

        let name: String = path
            .iter()
            .map(|&id| format!("@{}", module.get_ident(id)))
            .collect::<Vec<_>>()
            .join("::");
        let given = universal
            .iter()
            .filter_map(|&i| match bindings.get(var(i)) {
                Some(Binding::Type(ty)) => Some(format!(
                    "{} = {}",
                    generic_param_name(ctx, module, var(i)).unwrap_or("T"),
                    env.show(ty)
                )),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(", ");
        // one label per op: two operands of one op say the same thing
        let mut seen: AHashSet<OpId> = AHashSet::new();
        found.retain(|f| seen.insert(f.op));
        let more = found.len().saturating_sub(SHOWN);
        // what the callee's uses need of each universal parameter, as a bound it could be given
        let needs = needs_of(module, ctx, callee);
        let fixes: Vec<_> = universal
            .iter()
            .filter_map(|&i| add_bound_fix(module, ctx, var(i), &needs))
            .collect();
        // where each parameter is declared, so the fix has its line to show
        let declared_at: Vec<_> = universal
            .iter()
            .filter_map(|&i| {
                let (name_tokens, _) =
                    crate::parser::ir::traits::declared_sites(module, ctx, var(i))?;
                Some((name_tokens[0], generic_param_name(ctx, module, var(i))?))
            })
            .collect();
        cx.diagnostics()
            .error_with(call, InstantiationFails::diag(&name, &given), |b| {
                let mut b = b.fixes(fixes);
                if !given.is_empty() {
                    for (token, param) in &declared_at {
                        b = b.expected_at_loc(
                            PassLoc::Token(*token),
                            format!("{param} is declared here, with no bound"),
                        );
                    }
                }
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
    let var = |i: usize| GenericVar {
        owner: callee,
        index: i as u32,
    };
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

// MARK: What a parameter is used as

/// What the ops of `func`'s body ask of its parameters, in body order.
fn needs_of(
    module: &crate::parser::ir::module::Module,
    ctx: &crate::parser::ir::context::Context,
    func: OpId,
) -> Vec<Need> {
    let env = TypeEnv::new(module, ctx, None);
    env.collect_needs();
    let mut ignored = Vec::new();
    for op in crate::parser::ir::walk::ops_under(module, func) {
        op_findings(&env, op, &mut ignored);
    }
    env.take_needs()
}

/// The bound that gives exactly `kinds`: `integer`, `float` or `number`.
fn bound_for(kinds: u8) -> Option<&'static str> {
    use crate::parser::ir::traits::{FLOAT, INT};
    match kinds {
        INT => Some("integer"),
        FLOAT => Some("float"),
        k if k == INT | FLOAT => Some("number"),
        _ => None,
    }
}

/// Everything one parameter's uses ask for, together: the kinds a type must have to serve them all.
fn kinds_needed(needs: &[Need], var: GenericVar) -> u8 {
    needs
        .iter()
        .filter(|n| n.var == var)
        .fold(0, |acc, n| acc | n.kinds)
}

/// An edit that gives the universal parameter `var` the bound its uses need (`T` -> `T: integer`),
/// when the source is there and the uses agree on one.
fn add_bound_fix(
    module: &crate::parser::ir::module::Module,
    ctx: &crate::parser::ir::context::Context,
    var: GenericVar,
    needs: &[Need],
) -> Option<dark_lang_diagnostics::basic::Fix> {
    use dark_lang_diagnostics::basic::{Applicability, Confidence};
    let word = bound_for(kinds_needed(needs, var))?;
    let name = generic_param_name(ctx, module, var)?;
    let ([first, last], _) = crate::parser::ir::traits::declared_sites(module, ctx, var)?;
    let fix = crate::parser::utils::replace_tokens_fix(
        module,
        first,
        last,
        &format!("{name}: {word}"),
        format!("bound `{name}` by `{word}`, which is all its uses need"),
    )?;
    Some(
        fix.with_confidence(Confidence::Medium)
            .with_applicability(Applicability::MaybeIncorrect),
    )
}

/// A universal parameter stands for one type, so what the body asks of it has to be satisfiable
/// by one type: `arith.addi` wants an integer and `arith.addf` a float, and nothing is both. Reported
/// where the function is written, not at some later call, unless the uses are in different arms of a
/// `type.if`.
pub(super) fn verify_definitions(cx: &VerifyCx<'_>, ops: &[OpId]) {
    let (module, ctx) = (cx.module(), cx.ctx());
    let generics_key = module.keys.generics;
    let func_name = module.intern_string("func.func");
    for &func in ops {
        if module.op(func).name != func_name {
            continue;
        }
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) else {
            continue;
        };
        let Some((_, list)) = items.iter().find(|(k, _)| *k == generics_key) else {
            continue;
        };
        let Some(AttrValue::List(params, _)) = ctx.get_attr(*list) else {
            continue;
        };
        let var = |i: usize| GenericVar {
            owner: func,
            index: i as u32,
        };
        let declared: Vec<Option<String>> = (0..params.len())
            .map(|i| declared_constraint(module, ctx, var(i)))
            .collect();
        let any_universal = declared.iter().any(|d| d.as_deref() == Some(UNIVERSAL));
        if !any_universal {
            continue;
        }

        let needs = needs_of(module, ctx, func);
        let is_universal = |v: GenericVar| {
            declared.get(v.index as usize).and_then(|d| d.as_deref()) == Some(UNIVERSAL)
        };

        let mut reported: AHashSet<GenericVar> = AHashSet::new();
        for (i, need) in needs.iter().enumerate() {
            if !is_universal(need.var) || reported.contains(&need.var) {
                continue;
            }
            let clash = needs[..i].iter().find(|earlier| {
                earlier.var == need.var
                    && earlier.arm == need.arm
                    && (earlier.kinds & need.kinds == 0
                        || matches!((earlier.exact, need.exact), (Some(a), Some(b)) if a != b))
            });
            let Some(earlier) = clash else { continue };
            reported.insert(need.var);
            let name = generic_param_name(ctx, module, need.var).unwrap_or("T");
            let (first, second) = (earlier.word, need.word);
            let first_op = earlier.op;
            cx.diagnostics().error_with(
                need.op,
                ConflictingNeeds::diag(name, first, second),
                |b| b.expected_at_loc(PassLoc::Op(first_op), format!("needs {first}, here")),
            );
        }
    }
}
