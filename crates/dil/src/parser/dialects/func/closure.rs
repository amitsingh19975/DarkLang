//! Closures: a function and the values it captures, as one value.
//!
//! ```text
//! %c = func.closure @body(%a, %b) : (index) -> i64     the closure: calling it takes an index and gives an i64
//! %r = func.call_closure %c(%i) : (index) -> i64
//! ```
//!
//! `@body` is an ordinary function that takes the address of the captured values first: `@body(%env: ptr, %i: index) -> i64`, which reads what it
//! captured from `%env` (a struct of the captured values, in the order they are written, `ptr.field` finds each). The value of a closure is a
//! `struct<fn: (ptr, index) -> i64, env: ptr>`: the function and the address of its environment, which is room in the frame of the function that made
//! the closure (`ptr.alloca`). So a closure lives as long as that function runs, which is all a parallel loop or a callback that is called and forgotten
//! needs; one that outlives it is to be made with the captures on the heap by the front end, as a plain struct of these two.
//!
//! Both ops are lowered to what the IR already has (`ptr.alloca`, `ptr.field`, `ptr.store`, `func.constant`, `struct.make`, `struct.extract`,
//! `func.call_indirect`), so the VM and the JIT need nothing of their own.

use smallvec::{SmallVec, smallvec};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, TypeId, ValueId},
        layout,
        loc::TokenSpanIndex,
        module::Module,
        types::{AggKind, Field, Repr, Type, TypeSig},
    },
    rewrite::{OpSpec, Outcome, PatternSet, Rewriter},
};

/// The type of the closure that is called with `sig`: `struct<fn: (ptr, inputs…) -> outputs, env: ptr>`. (`intern` makes a type, `name` a field name.)
pub(super) fn closure_type(
    intern: &mut dyn FnMut(Type) -> TypeId,
    name: &mut dyn FnMut(&str) -> dark_lang_common::value_store::StringLiteralId,
    sig: &TypeSig,
) -> TypeId {
    let ptr = intern(Type::Ptr);
    let mut inputs: SmallVec<[TypeId; 1]> = smallvec![ptr];
    inputs.extend(sig.inputs.iter().copied());
    let function = intern(Type::Func(TypeSig {
        inputs,
        outputs: sig.outputs.clone(),
    }));
    let fields = smallvec![
        Field {
            name: name("fn"),
            ty: function
        },
        Field {
            name: name("env"),
            ty: ptr
        },
    ];
    intern(Type::Aggregate {
        kind: AggKind::Struct,
        fields,
        repr: Repr::C,
    })
}

/// The call signature a closure type has (the function without the environment), if `ty` is one.
pub(crate) fn closure_sig(ctx: &Context, module: &Module, ty: TypeId) -> Option<TypeSig> {
    let Some(Type::Aggregate { kind: AggKind::Struct, fields, .. }) = ctx.get_type(ty.base()).cloned() else {
        return None;
    };
    let [function, env] = fields[..] else {
        return None;
    };
    if module.get_string(function.name) != "fn" || module.get_string(env.name) != "env" {
        return None;
    }
    let Some(Type::Func(sig)) = ctx.get_type(function.ty.base()).cloned() else {
        return None;
    };
    let (first, rest) = sig.inputs.split_first()?;
    matches!(ctx.get_type(first.base()), Some(Type::Ptr)).then(|| TypeSig {
        inputs: rest.iter().copied().collect(),
        outputs: sig.outputs.clone(),
    })
}

/// The environment of a closure that captures values of these types: `struct<c0: A, c1: B>`.
fn env_type(rw: &Rewriter<'_, '_>, captures: &[TypeId]) -> TypeId {
    let fields = captures
        .iter()
        .enumerate()
        .map(|(i, &ty)| Field {
            name: rw.module().intern_string(&format!("c{i}")),
            ty,
        })
        .collect();
    rw.ctx().intern_type(Type::Aggregate {
        kind: AggKind::Struct,
        fields,
        repr: Repr::C,
    })
}

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("func.closure")
        .named("closure-to-struct")
        .run(lower_closure);
    set.on("func.call_closure")
        .named("call-closure-to-call-indirect")
        .run(lower_call);
}

fn string_attr(rw: &Rewriter<'_, '_>, text: &str) -> crate::parser::ir::ids::AttrId {
    let id = rw.module().intern_string(text);
    rw.ctx()
        .intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
}

fn lower_closure(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let captured: SmallVec<[ValueId; 4]> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let types: SmallVec<[TypeId; 4]> = captured.iter().map(|&v| rw.module().value(v).ty).collect();
    let result = rw.module().value(*rw.results(op).first()?).ty;
    let Some(Type::Aggregate { fields, .. }) = rw.ctx().get_type(result.base()).cloned() else {
        return None;
    };
    let function_ty = fields.first()?.ty;
    let ptr = rw.ctx().intern_type(Type::Ptr);
    let callee = rw.m().attr(op, "callee")?.clone();
    let callee = rw.ctx().intern_attr(callee);

    // the environment: room for the captures in the frame, each stored where the layout puts it
    let env = if captured.is_empty() {
        let null = rw.create_before(op, OpSpec::new("ptr.null").result(ptr));
        rw.results(null)[0]
    } else {
        let env_ty = env_type(rw, &types);
        let size = layout::layout_of(rw.module(), rw.ctx(), env_ty)?.size.max(1);
        let index = rw.ctx().intern_type(Type::Index);
        let id = rw.module().intern_int(i128::from(size));
        let inner = rw
            .ctx()
            .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed {
            value: inner,
            ty: index,
            span: TokenSpanIndex::INVALID,
        });
        let bytes = rw.constant(op, typed, index);
        let room = rw.create_before(op, OpSpec::new("ptr.alloca").operand(bytes).result(ptr));
        let env = rw.results(room)[0];
        let env_attr = rw.ctx().intern_attr(AttrValue::Type(env_ty, TokenSpanIndex::INVALID));
        for (i, &value) in captured.iter().enumerate() {
            let at = string_attr(rw, &format!("c{i}"));
            let field = rw.create_before(
                op,
                OpSpec::new("ptr.field")
                    .operand(env)
                    .result(ptr)
                    .attr("type", env_attr)
                    .attr("field", at),
            );
            let place = rw.results(field)[0];
            rw.create_before(op, OpSpec::new("ptr.store").operands(&[value, place]));
        }
        env
    };

    let function = rw.create_before(
        op,
        OpSpec::new("func.constant")
            .result(function_ty)
            .attr("value", callee),
    );
    let function = rw.results(function)[0];
    let made = rw.create_before(
        op,
        OpSpec::new("struct.make")
            .operands(&[function, env])
            .result(result),
    );
    let closure = rw.results(made)[0];
    rw.replace(op, &[closure])
}

fn lower_call(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let operands: SmallVec<[ValueId; 4]> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let (&closure, args) = operands.split_first()?;
    let closure_ty = rw.module().value(closure).ty;
    let Some(Type::Aggregate { fields, .. }) = rw.ctx().get_type(closure_ty.base()).cloned() else {
        return None;
    };
    let ptr = rw.ctx().intern_type(Type::Ptr);
    let results: SmallVec<[TypeId; 2]> = rw
        .results(op)
        .iter()
        .map(|&v| rw.module().value(v).ty)
        .collect();
    // a closure made by `func.closure` is lowered first (that one is next to this call in the same round)
    if rw.m().defined_by(closure, "func.closure").is_some() {
        return None;
    }
    // the function of a closure that is known is called directly, with the environment: no function value, so the native code has nothing to
    // call through, and the optimizer sees the call
    if let Some(make) = rw.m().defined_by(closure, "struct.make") {
        if let Some([function, env]) = rw.operands::<2>(make) {
            if let Some(constant) = rw.m().defined_by(function, "func.constant") {
                if let Some(callee) = rw.m().attr(constant, "value").cloned() {
                    let callee = rw.ctx().intern_attr(callee);
                    let mut call = OpSpec::new("func.call")
                        .operand(env)
                        .attr("callee", callee);
                    for &arg in args {
                        call = call.operand(arg);
                    }
                    for ty in results.iter().copied() {
                        call = call.result(ty);
                    }
                    let done = rw.replace_with(op, call);
                    // the pair is not needed when this was its only use: nothing is left of the closure but the call
                    if rw.user_ops(closure).iter().all(|&u| u == op) {
                        let _ = rw.erase(make);
                        if rw.user_ops(function).iter().all(|&u| u == make) {
                            let _ = rw.erase(constant);
                        }
                    }
                    return done;
                }
            }
        }
    }
    let (fn_attr, env_attr) = (string_attr(rw, "fn"), string_attr(rw, "env"));
    let function = rw.create_before(
        op,
        OpSpec::new("struct.extract")
            .operand(closure)
            .result(fields.first()?.ty)
            .attr("field", fn_attr),
    );
    let function = rw.results(function)[0];
    let env = rw.create_before(
        op,
        OpSpec::new("struct.extract")
            .operand(closure)
            .result(ptr)
            .attr("field", env_attr),
    );
    let env = rw.results(env)[0];
    let mut call = OpSpec::new("func.call_indirect").operands(&[function, env]);
    for &arg in args {
        call = call.operand(arg);
    }
    for ty in results {
        call = call.result(ty);
    }
    let made = rw.create_before(op, call);
    let values: SmallVec<[ValueId; 2]> = rw.results(made).iter().copied().collect();
    rw.replace(op, &values)
}
