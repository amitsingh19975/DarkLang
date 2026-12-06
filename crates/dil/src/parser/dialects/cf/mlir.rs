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
    if module.get_string(data.name) == "cf.switch" {
        // the flag, the arguments of the default target, then the arguments of the others: how many of each, and the value of each case
        let default = data.successors.first().map_or(0, |s| s.args.len()) as i32;
        let cases: Vec<i32> = data
            .successors
            .iter()
            .skip(1)
            .map(|s| s.args.len() as i32)
            .collect();
        attrs.set(
            "operandSegmentSizes",
            MlirAttr::DenseI32(vec![1, default, cases.iter().sum()]),
        );
        attrs.set("case_operand_segments", MlirAttr::DenseI32(cases));
        let key = module.keys.case_values;
        let int_of = |v: &crate::parser::ir::attr::AttrValue| match v {
            crate::parser::ir::attr::AttrValue::Int(id, _) => module.get_int(*id).map(|n| n as i64),
            _ => None,
        };
        let values: Vec<i64> = match _ctx.get_attr(data.attrs) {
            Some(crate::parser::ir::attr::AttrValue::Dict(items, _)) => items
                .iter()
                .find(|(k, _)| *k == key)
                .and_then(|(_, v)| _ctx.get_attr(*v))
                .and_then(|v| match v {
                    crate::parser::ir::attr::AttrValue::List(items, _) => Some(items),
                    _ => None,
                })
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|v| match v {
                            crate::parser::ir::attr::AttrValue::Typed { value, .. } => {
                                _ctx.get_attr(*value).and_then(int_of)
                            }
                            other => int_of(other),
                        })
                        .collect()
                })
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        if let Some(flag) = data.operands.first() {
            attrs.set(
                "case_values",
                MlirAttr::DenseInts(values, module.value(flag.value).ty),
            );
        }
        return Ok(());
    }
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
pub(super) fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
) -> Result<bool, String> {
    use crate::{
        parser::ir::{
            attr::AttrValue,
            mlir::operands_of,
            template::{Spec, Template},
            types::Type,
        },
        vm::panic::{ArgKind, PanicSite, register_panic},
    };
    if module.get_string(module.op(op).name) != "cf.panic" {
        return Ok(false);
    }
    let strings = |key: &str| -> Vec<String> {
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) else {
            return Vec::new();
        };
        let key = module.attr_key(key);
        let Some((_, value)) = items.iter().find(|(k, _)| *k == key) else {
            return Vec::new();
        };
        match ctx.get_attr(*value) {
            Some(AttrValue::Str(s, _)) => vec![module.get_string(*s).to_owned()],
            Some(AttrValue::List(values, _)) => values
                .iter()
                .filter_map(|v| {
                    if let AttrValue::Str(s, _) = v {
                        Some(module.get_string(*s).to_owned())
                    } else {
                        None
                    }
                })
                .collect(),
            _ => Vec::new(),
        }
    };
    let data = module.op(op);
    let msg =
        Template::parse(&strings("msg").pop().unwrap_or_default()).map_err(|e| e.to_string())?;
    let labels_text = strings("labels");
    let mut labels = Vec::new();
    let mut templates = vec![msg.clone()];
    for pair in labels_text.chunks(2) {
        if let [part, text] = pair {
            let template = Template::parse(text).map_err(|e| e.to_string())?;
            if let Some(at) = module
                .capture_span(data.loc, part)
                .and_then(|l| crate::parser::ir::source::position_of(ctx, module, l))
            {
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
                    let (_, mut made) = word_of(
                        ctx,
                        module,
                        module.value(data.operands[at].value).ty,
                        values[at],
                        emit,
                        i64t,
                    )?;
                    words.append(&mut made);
                    at += 1;
                }
                kinds.push(ArgKind::Str);
            } else {
                let (kind, mut made) = word_of(
                    ctx,
                    module,
                    module.value(data.operands[at].value).ty,
                    values[at],
                    emit,
                    i64t,
                )?;
                words.append(&mut made);
                kinds.push(kind);
                at += 1;
            }
        }
    }
    let captures = msg
        .captures()
        .map(str::to_owned)
        .chain(
            templates
                .iter()
                .flat_map(|t| t.captures().map(str::to_owned)),
        )
        .filter_map(|name| {
            let place = module
                .capture_span(data.loc, &name)
                .and_then(|l| crate::parser::ir::source::position_of(ctx, module, l))?;
            let text: String = place.text.chars().skip(place.col).take(place.len).collect();
            Some((name, text))
        })
        .collect();
    let (function, line, col) = crate::parser::ir::source::op_place(module, op);
    let primary = module
        .capture_span(data.loc, "whole")
        .and_then(|l| crate::parser::ir::source::position_of(ctx, module, l))
        .or_else(|| crate::parser::ir::source::position_of(ctx, module, data.loc));
    let site = register_panic(PanicSite {
        msg,
        primary,
        labels,
        captures,
        kinds,
        place: crate::vm::heap::CheckSite {
            function,
            line,
            col,
            table: None,
        },
    });

    // the words go in a static array on the stack (hoisted to the function's entry block so LLVM treats it as a
    // static alloca and can inline checked arithmetic helpers into hot loops; dead when the panic branch is folded away).
    let ptr = ctx.intern_type(Type::Ptr);
    let (count, array) = if words.is_empty() {
        let count = emit.op(
            "arith.constant",
            &[],
            &[i64t],
            vec![("value", MlirAttr::Int(0, Some(i64t)))],
        )[0];
        let array = emit.op("llvm.mlir.zero", &[], &[ptr], vec![])[0];
        (count, array)
    } else {
        let count = emit.entry_op(
            "arith.constant",
            &[],
            &[i64t],
            vec![("value", MlirAttr::Int(words.len() as i64, Some(i64t)))],
        )[0];
        let array = emit.entry_op(
            "llvm.alloca",
            &[count],
            &[ptr],
            vec![("elem_type", MlirAttr::Type(i64t))],
        )[0];
        (count, array)
    };
    for (at, word) in words.iter().enumerate() {
        let slot = if at == 0 {
            array
        } else {
            let index = emit.op(
                "arith.constant",
                &[],
                &[i64t],
                vec![("value", MlirAttr::Int(at as i64, Some(i64t)))],
            )[0];
            emit.op(
                "llvm.getelementptr",
                &[array, index],
                &[ptr],
                vec![
                    ("elem_type", MlirAttr::Type(i64t)),
                    ("rawConstantIndices", MlirAttr::DenseI32(vec![i32::MIN])),
                ],
            )[0]
        };
        emit.op("llvm.store", &[*word, slot], &[], vec![]);
    }
    let number = emit.op(
        "arith.constant",
        &[],
        &[i64t],
        vec![("value", MlirAttr::Int(site as i64, Some(i64t)))],
    )[0];
    emit.op(
        "func.call",
        &[number, array, count],
        &[],
        vec![(
            "callee",
            MlirAttr::Symbol("__internal_dark_panic".to_owned()),
        )],
    );
    emit.helpers.push("__internal_dark_panic".to_owned());
    emit.op("llvm.unreachable", &[], &[], vec![]);
    Ok(true)
}

/// The 64-bit words that stand for a value of a message (one, or two for an integer of more than 64 bits), and what the value is.
fn word_of(
    ctx: &Context,
    module: &Module,
    ty: crate::parser::ir::ids::TypeId,
    mlir: crate::parser::ir::mlir::MlirValue,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
    i64t: crate::parser::ir::ids::TypeId,
) -> Result<
    (
        crate::vm::panic::ArgKind,
        Vec<crate::parser::ir::mlir::MlirValue>,
    ),
    String,
> {
    use crate::{
        parser::ir::{
            mlir::MlirAttr,
            types::{FloatKind, Type},
        },
        vm::panic::ArgKind,
    };
    Ok(match ctx.get_type(ty.base()).cloned() {
        Some(Type::Integer(1)) => (
            ArgKind::Bool,
            vec![emit.op("arith.extui", &[mlir], &[i64t], vec![])[0]],
        ),
        Some(kind @ Type::Integer(_)) => {
            let Type::Integer(bits) = kind else {
                unreachable!()
            };
            if bits > 128 {
                return Err(format!("an integer of {bits} bits cannot be in a message"));
            }
            if bits > 64 {
                // the low word, and the high one shifted down
                let sixty_four = emit.op(
                    "arith.constant",
                    &[],
                    &[ty],
                    vec![("value", MlirAttr::Int(64, Some(ty)))],
                )[0];
                let high = emit.op("arith.shrui", &[mlir, sixty_four], &[ty], vec![])[0];
                let (lo, hi) = (
                    emit.op("arith.trunci", &[mlir], &[i64t], vec![])[0],
                    emit.op("arith.trunci", &[high], &[i64t], vec![])[0],
                );
                (ArgKind::Wide { bits }, vec![lo, hi])
            } else {
                let word = if bits == 64 {
                    mlir
                } else {
                    emit.op("arith.extui", &[mlir], &[i64t], vec![])[0]
                };
                (ArgKind::Int { bits }, vec![word])
            }
        }
        Some(Type::Index) => (
            ArgKind::Int { bits: 64 },
            vec![emit.op("arith.index_cast", &[mlir], &[i64t], vec![])[0]],
        ),
        Some(Type::Ptr) => (
            ArgKind::Ptr,
            vec![emit.op("llvm.ptrtoint", &[mlir], &[i64t], vec![])[0]],
        ),
        Some(Type::Float(kind @ (FloatKind::F16 | FloatKind::BF16))) => {
            let half = ctx.intern_type(Type::Integer(16));
            let bits = emit.op("arith.bitcast", &[mlir], &[half], vec![])[0];
            (
                if kind == FloatKind::F16 {
                    ArgKind::F16
                } else {
                    ArgKind::BF16
                },
                vec![emit.op("arith.extui", &[bits], &[i64t], vec![])[0]],
            )
        }
        Some(Type::Float(kind @ (FloatKind::F80 | FloatKind::F128))) => {
            // the bits as an `i128`, in two words, the low one first (the JIT holds an `f80` as that integer already, and an `f128` as a float)
            let wide = ctx.intern_type(Type::Integer(128));
            let bits = if kind == FloatKind::F128 {
                emit.op("arith.bitcast", &[mlir], &[wide], vec![])[0]
            } else {
                mlir
            };
            let sixty_four = emit.op(
                "arith.constant",
                &[],
                &[wide],
                vec![("value", MlirAttr::Int(64, Some(wide)))],
            )[0];
            let high = emit.op("arith.shrui", &[bits, sixty_four], &[wide], vec![])[0];
            let (lo, hi) = (
                emit.op("arith.trunci", &[bits], &[i64t], vec![])[0],
                emit.op("arith.trunci", &[high], &[i64t], vec![])[0],
            );
            (
                if kind == FloatKind::F80 {
                    ArgKind::F80
                } else {
                    ArgKind::F128
                },
                vec![lo, hi],
            )
        }
        Some(Type::Float(FloatKind::F64)) => (
            ArgKind::F64,
            vec![emit.op("arith.bitcast", &[mlir], &[i64t], vec![])[0]],
        ),
        Some(Type::Float(FloatKind::F32)) => {
            let f64t = ctx.intern_type(Type::Float(FloatKind::F64));
            let wide = emit.op("arith.extf", &[mlir], &[f64t], vec![])[0];
            (
                ArgKind::F32,
                vec![emit.op("arith.bitcast", &[wide], &[i64t], vec![])[0]],
            )
        }
        // the fields of a struct, one after the other (the position is where LLVM counts the field: the layout may reorder them)
        Some(Type::Struct { fields, layout }) if !layout.contains(crate::parser::ir::types::StructLayout::PACKED) => {
            let mut kinds = Vec::new();
            let mut words = Vec::new();
            for field in &fields {
                let at =
                    crate::parser::dialects::aggregate::mlir::position(module, ctx, ty, field.name)
                        .ok_or("a field of a struct has no place")?;
                let part = emit.op(
                    "llvm.extractvalue",
                    &[mlir],
                    &[field.ty],
                    vec![("position", MlirAttr::DenseI64(vec![at as i64]))],
                )[0];
                let (kind, mut made) = word_of(ctx, module, field.ty, part, emit, i64t)?;
                kinds.push((module.get_string(field.name).to_owned(), kind));
                words.append(&mut made);
            }
            (ArgKind::Struct { fields: kinds }, words)
        }
        // the first lanes of a vector
        Some(Type::Vector { elem, dims }) => {
            let [crate::parser::ir::types::VecDim::Fixed(total) | crate::parser::ir::types::VecDim::Scalable(total)] = dims[..] else {
                return Err("only a vector of one dimension can be in a message".into());
            };
            let total = total as usize;
            let shown = total.min(crate::vm::panic::SHOWN_LANES);
            let mut words = Vec::new();
            let mut element_kind = None;
            for lane in 0..shown {
                let part = emit.op(
                    "vector.extract",
                    &[mlir],
                    &[elem],
                    vec![("static_position", MlirAttr::DenseI64(vec![lane as i64]))],
                )[0];
                let (kind, mut made) = word_of(ctx, module, elem, part, emit, i64t)?;
                element_kind.get_or_insert(kind);
                words.append(&mut made);
            }
            let elem_kind = match element_kind {
                Some(kind) => kind,
                None => word_of_kind(ctx, module, elem)?,
            };
            (
                ArgKind::Vector {
                    shown,
                    total,
                    elem: Box::new(elem_kind),
                },
                words,
            )
        }
        other => {
            return Err(format!(
                "a value of {other:?} cannot be in a message for native code"
            ));
        }
    })
}

/// What a value of type `ty` is, with no code (for a vector of no lanes shown).
fn word_of_kind(
    ctx: &Context,
    _module: &Module,
    ty: crate::parser::ir::ids::TypeId,
) -> Result<crate::vm::panic::ArgKind, String> {
    use crate::{parser::ir::types::Type, vm::panic::ArgKind};
    match ctx.get_type(ty.base()) {
        Some(Type::Integer(1)) => Ok(ArgKind::Bool),
        Some(Type::Integer(bits)) if *bits <= 64 => Ok(ArgKind::Int { bits: *bits }),
        _ => Err("an empty vector of that element is not written".into()),
    }
}

