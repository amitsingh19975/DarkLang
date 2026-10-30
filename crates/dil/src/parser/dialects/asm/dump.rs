//! Printing `asm.block` and its body in the syntax it was written in.

use std::fmt;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
    ids::AsmOperandsId,
    module::Module,
    op::Op,
};

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    item: DumpItem<'_>,
) -> Option<fmt::Result> {
    let DumpItem::Operation(op) = item else {
        return None;
    };
    match module.get_string(op.name) {
        "asm.block" => block(w, ctx, module, op),
        "asm.inst" => instruction(w, ctx, module, op),
        "asm.label" => {
            let name = string(ctx, module, op, "name")?;
            Some(w.write_str(&format!("{name}:")))
        }
        "asm.directive" => directive(w, ctx, module, op),
        "asm.raw" => raw(w, ctx, module, op),
        _ => None,
    }
}

fn attr<'c>(ctx: &'c Context, module: &Module, op: &Op, key: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            ctx.get_attr(*v)
        }
        _ => None,
    }
}

fn string(ctx: &Context, module: &Module, op: &Op, key: &str) -> Option<&'static str> {
    match attr(ctx, module, op, key)? {
        AttrValue::Str(s, _) => Some(module.get_string(*s)),
        _ => None,
    }
}

fn operands<'a>(
    module: &'a Module,
    op: &Op,
) -> Option<&'a [crate::parser::ir::operands::AsmOperand]> {
    if !op.payload.is_valid() {
        return None;
    }
    let (id, _) = op.payload.to_u32s();
    module.asm_operands.get(id as usize).map(|b| &**b)
}

fn strings(ctx: &Context, module: &Module, op: &Op, key: &str) -> Vec<&'static str> {
    match attr(ctx, module, op, key) {
        Some(AttrValue::List(items, _)) => items
            .iter()
            .filter_map(|v| match v {
                AttrValue::Str(s, _) => Some(module.get_string(*s)),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn instruction(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let mnemonic = string(ctx, module, op, "mnemonic")?;
    let ops = operands(module, op)?;
    let decorators: Vec<(usize, &str)> = match attr(ctx, module, op, "decorators") {
        Some(AttrValue::List(items, _)) => items
            .iter()
            .filter_map(|v| {
                let AttrValue::Dict(fields, _) = v else {
                    return None;
                };
                let key = |k: &str| module.attr_key(k);
                let field = |k| {
                    fields
                        .iter()
                        .find(|(f, _)| *f == k)
                        .and_then(|(_, v)| ctx.get_attr(*v))
                };
                let index = match field(key("operand"))? {
                    AttrValue::Int(id, _) => module.integer(*id)?.to_usize()?,
                    _ => return None,
                };
                let text = match field(key("text"))? {
                    AttrValue::Str(s, _) => module.get_string(*s),
                    _ => return None,
                };
                Some((index, text))
            })
            .collect(),
        _ => Vec::new(),
    };
    Some((|| {
        if let Some(p) = string(ctx, module, op, "predicate") {
            w.write_str(p)?;
            w.write_str(" ")?;
        }
        for prefix in strings(ctx, module, op, "prefixes") {
            w.write_str(prefix)?;
            w.write_str(" ")?;
        }
        // `%r = Op %t %a`: the first operand is written before the opcode, the rest separated by spaces
        let result_first = attr(ctx, module, op, "result_first").is_some() && !ops.is_empty();
        if result_first {
            w.write_asm_operand(ctx, module, &ops[0])?;
            w.write_str(" = ")?;
        }
        w.write_str(mnemonic)?;
        for (i, operand) in ops.iter().enumerate().skip(result_first as usize) {
            let first = i == result_first as usize;
            w.write_str(if first || result_first { " " } else { ", " })?;
            w.write_asm_operand(ctx, module, operand)?;
            for (_, text) in decorators.iter().filter(|(at, _)| *at == i) {
                w.write_str(" ")?;
                w.write_str(text)?;
            }
        }
        Ok(())
    })())
}

fn directive(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let name = string(ctx, module, op, "name")?;
    let ops = operands(module, op)?;
    let comma = attr(ctx, module, op, "comma").is_some();
    Some((|| {
        w.write_str(".")?;
        w.write_str(name)?;
        for (i, operand) in ops.iter().enumerate() {
            w.write_str(if i == 0 {
                " "
            } else if comma {
                ", "
            } else {
                " "
            })?;
            w.write_asm_operand(ctx, module, operand)?;
        }
        Ok(())
    })())
}

fn raw(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let Some(AttrValue::List(words, _)) = attr(ctx, module, op, "words") else {
        return None;
    };
    Some((|| {
        w.write_str(".inst")?;
        for (i, word) in words.iter().enumerate() {
            w.write_str(if i == 0 { " " } else { ", " })?;
            w.write_attr_value(ctx, module, word, true)?;
        }
        Ok(())
    })())
}

/// `ins(...)` / `outs(...)` entry registers: `(class, register)`.
fn registers(
    ctx: &Context,
    module: &Module,
    op: &Op,
    key: &str,
) -> Vec<(Option<&'static str>, &'static str)> {
    let Some(AttrValue::List(items, _)) = attr(ctx, module, op, key) else {
        return Vec::new();
    };
    let (reg_key, class_key) = (module.intern_string("reg"), module.intern_string("class"));
    items
        .iter()
        .filter_map(|v| {
            let AttrValue::Dict(fields, _) = v else {
                return None;
            };
            let field = |k| {
                fields
                    .iter()
                    .find(|(f, _)| *f == k)
                    .and_then(|(_, v)| ctx.get_attr(*v))
            };
            let reg = match field(reg_key)? {
                AttrValue::Str(s, _) => module.get_string(*s),
                _ => return None,
            };
            let class = match field(class_key) {
                Some(AttrValue::Str(s, _)) => Some(module.get_string(*s)),
                _ => None,
            };
            Some((class, reg))
        })
        .collect()
}

fn block(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let arch = string(ctx, module, op, "arch")?;
    let ins = registers(ctx, module, op, "inputs");
    let outs = registers(ctx, module, op, "outputs");
    if ins.len() != op.operands.len() || outs.len() != op.results.len() || op.regions.len() > 1 {
        return None;
    }
    let body = match op.regions.first() {
        Some(&r) => Some(*module.region(r).blocks.first()?),
        None => None,
    };
    Some((|| {
        w.write_str("asm.block ")?;
        w.write_str(arch)?;

        if !ins.is_empty() {
            w.write_str(" ins(")?;
            for (i, ((class, reg), used)) in ins.iter().zip(&op.operands).enumerate() {
                if i != 0 {
                    w.write_str(", ")?;
                }
                if let Some(class) = class {
                    w.write_str(class)?;
                    w.write_str(" ")?;
                }
                w.write_str(reg)?;
                w.write_str(" = ")?;
                w.write_uses(module, std::slice::from_ref(used))?;
            }
            w.write_str(")")?;
        }
        if !outs.is_empty() {
            w.write_str(" outs(")?;
            for (i, ((class, reg), (result, _))) in outs.iter().zip(&op.results).enumerate() {
                if i != 0 {
                    w.write_str(", ")?;
                }
                if let Some(class) = class {
                    w.write_str(class)?;
                    w.write_str(" ")?;
                }
                w.write_str(reg)?;
                w.write_str(" : ")?;
                w.write_type(ctx, module, module.value(*result).ty)?;
            }
            w.write_str(")")?;
        }
        if attr(ctx, module, op, "clobbers").is_some() {
            w.write_str(" clobbers")?;
            if attr(ctx, module, op, "exact_clobbers").is_some() {
                w.write_str(" exact")?;
            }
            w.write_str("(")?;
            w.write_str(&strings(ctx, module, op, "clobbers").join(", "))?;
            w.write_str(")")?;
        }
        for modifier in ["volatile", "pure", "readonly"] {
            if attr(ctx, module, op, modifier).is_some() {
                w.write_str(" ")?;
                w.write_str(modifier)?;
            }
        }
        w.write_extra_attrs(
            ctx,
            module,
            op.attrs,
            &[
                "arch",
                "inputs",
                "outputs",
                "clobbers",
                "exact_clobbers",
                "volatile",
                "pure",
                "readonly",
            ],
            " attributes ",
        )?;

        w.write_str(" {\n")?;
        w.indent();
        if let Some(b) = body {
            w.write_block_ops(ctx, module, b)?;
        }
        w.dedent();
        w.pad()?;
        w.write_str("}")
    })())
}

#[allow(dead_code)]
fn _unused(_: AsmOperandsId) {}
