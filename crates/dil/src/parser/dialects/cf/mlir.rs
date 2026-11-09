//! `cf` for MLIR: `cond_br` has three operand groups (the condition and the arguments of each target), whose sizes it wants as an attribute.

use crate::parser::ir::{
    context::Context,
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
};

pub(super) fn attrs(
    _ctx: &Context,
    module: &Module,
    op: OpId,
    attrs: &mut MlirAttrs,
) -> Result<(), String> {
    let data = module.op(op);
    if module.get_string(data.name) == "cf.cond_br" {
        let taken = data.successors.first().map_or(0, |s| s.args.len()) as i32;
        let not_taken = data.successors.get(1).map_or(0, |s| s.args.len()) as i32;
        attrs.set(
            "operandSegmentSizes",
            MlirAttr::DenseI32(vec![1, taken, not_taken]),
        );
    }
    Ok(())
}

/// `cf.panic` for MLIR: the bits of its values go to the runtime one at a time, then the number of the site, whose templates and places are kept in the table
/// (`vm::panic`); nothing of the message is in the code. The block ends in `llvm.unreachable`, so LLVM treats it as cold and folds whatever leads only here.
/// (`cf.assert` is made a branch to a `cf.panic` first, by `lower-asserts`.)
pub(super) fn convert(ctx: &Context, module: &Module, op: OpId, emit: &mut crate::parser::ir::mlir::MlirEmit) -> Result<bool, String> {
    use crate::{
        parser::ir::{
            attr::AttrValue,
            mlir::operands_of,
            template::{Spec, Template},
            types::{FloatKind, Type},
        },
        vm::panic::{ArgKind, PanicSite, register_panic},
    };
    if module.get_string(module.op(op).name) != "cf.panic" {
        return Ok(false);
    }
    let strings = |key: &str| -> Vec<String> {
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) else { return Vec::new() };
        let key = module.attr_key(key);
        let Some((_, value)) = items.iter().find(|(k, _)| *k == key) else { return Vec::new() };
        match ctx.get_attr(*value) {
            Some(AttrValue::Str(s, _)) => vec![module.get_string(*s).to_owned()],
            Some(AttrValue::List(values, _)) => values.iter().filter_map(|v| if let AttrValue::Str(s, _) = v { Some(module.get_string(*s).to_owned()) } else { None }).collect(),
            _ => Vec::new(),
        }
    };
    let data = module.op(op);
    let msg = Template::parse(&strings("msg").pop().unwrap_or_default()).map_err(|e| e.to_string())?;
    let labels_text = strings("labels");
    let mut labels = Vec::new();
    let mut templates = vec![msg.clone()];
    for pair in labels_text.chunks(2) {
        if let [part, text] = pair {
            let template = Template::parse(text).map_err(|e| e.to_string())?;
            if let Some(at) = module.capture_span(data.loc, part).and_then(|l| crate::parser::ir::source::position_of(ctx, module, l)) {
                labels.push((at, template.clone()));
            }
            templates.push(template);
        }
    }
    // what each operand is, to pass its bits and to write it again
    let i64t = ctx.intern_type(Type::Integer(64));
    let mut kinds = Vec::new();
    let mut words = Vec::new();
    let values = operands_of(module, op);
    let mut at = 0;
    for template in &templates {
        for spec in template.value_specs() {
            if spec == Spec::Str {
                // a pointer and a length
                for _ in 0..2 {
                    let (_, word) = word_of(ctx, module, data.operands[at].value, values[at], emit, i64t)?;
                    words.push(word);
                    at += 1;
                }
                kinds.push(ArgKind::Str);
            } else {
                let (kind, word) = word_of(ctx, module, data.operands[at].value, values[at], emit, i64t)?;
                words.push(word);
                kinds.push(kind);
                at += 1;
            }
        }
    }
    let captures = msg
        .captures()
        .map(str::to_owned)
        .chain(templates.iter().flat_map(|t| t.captures().map(str::to_owned)))
        .filter_map(|name| {
            let place = module.capture_span(data.loc, &name).and_then(|l| crate::parser::ir::source::position_of(ctx, module, l))?;
            let text: String = place.text.chars().skip(place.col).take(place.len).collect();
            Some((name, text))
        })
        .collect();
    let (function, line, col) = crate::parser::ir::source::op_place(module, op);
    let primary = module.capture_span(data.loc, "whole").and_then(|l| crate::parser::ir::source::position_of(ctx, module, l)).or_else(|| crate::parser::ir::source::position_of(ctx, module, data.loc));
    let site = register_panic(PanicSite { msg, primary, labels, captures, kinds, place: crate::vm::heap::CheckSite { function, line, col, table: None } });

    for word in words {
        emit.op("func.call", &[word], &[], vec![("callee", MlirAttr::Symbol("__internal_dark_panic_arg".to_owned()))]);
        emit.helpers.push("__internal_dark_panic_arg".to_owned());
    }
    let number = emit.op("arith.constant", &[], &[i64t], vec![("value", MlirAttr::Int(site as i64, Some(i64t)))])[0];
    emit.op("func.call", &[number], &[], vec![("callee", MlirAttr::Symbol("__internal_dark_panic".to_owned()))]);
    emit.helpers.push("__internal_dark_panic".to_owned());
    emit.op("llvm.unreachable", &[], &[], vec![]);
    Ok(true)
}

/// The 64 bits that stand for a value of a message, and what the value is.
fn word_of(
    ctx: &Context,
    module: &Module,
    value: crate::parser::ir::ids::ValueId,
    mlir: crate::parser::ir::mlir::MlirValue,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
    i64t: crate::parser::ir::ids::TypeId,
) -> Result<(crate::vm::panic::ArgKind, crate::parser::ir::mlir::MlirValue), String> {
    use crate::{
        parser::ir::types::{FloatKind, Type},
        vm::panic::ArgKind,
    };
    let ty = module.value(value).ty;
    Ok(match ctx.get_type(ty.base()).cloned() {
        Some(Type::Integer(1)) => (ArgKind::Bool, emit.op("arith.extui", &[mlir], &[i64t], vec![])[0]),
        Some(kind @ (Type::Integer(_) | Type::Signed(_) | Type::Unsigned(_))) => {
            let (bits, signed) = match kind {
                Type::Integer(b) => (b, None),
                Type::Signed(b) => (b, Some(true)),
                Type::Unsigned(b) => (b, Some(false)),
                _ => unreachable!(),
            };
            if bits > 64 {
                return Err(format!("an integer of {bits} bits cannot be in a message for native code"));
            }
            let word = if bits == 64 { mlir } else { emit.op("arith.extui", &[mlir], &[i64t], vec![])[0] };
            (ArgKind::Int { bits, signed }, word)
        }
        Some(Type::Index) => (ArgKind::Int { bits: 64, signed: None }, emit.op("arith.index_cast", &[mlir], &[i64t], vec![])[0]),
        Some(Type::Ptr) => (ArgKind::Ptr, emit.op("llvm.ptrtoint", &[mlir], &[i64t], vec![])[0]),
        Some(Type::Float(FloatKind::F64)) => (ArgKind::F64, emit.op("arith.bitcast", &[mlir], &[i64t], vec![])[0]),
        Some(Type::Float(FloatKind::F32)) => {
            let f64t = ctx.intern_type(Type::Float(FloatKind::F64));
            let wide = emit.op("arith.extf", &[mlir], &[f64t], vec![])[0];
            (ArgKind::F32, emit.op("arith.bitcast", &[wide], &[i64t], vec![])[0])
        }
        other => return Err(format!("a value of {other:?} cannot be in a message for native code")),
    })
}
