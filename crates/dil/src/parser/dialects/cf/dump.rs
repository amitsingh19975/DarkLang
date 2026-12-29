//! Printing `cf` ops in their custom syntax.

use std::fmt;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
    module::Module,
    op::Op,
    template::{Piece, Spec, Template},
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
    if !op.results.is_empty() {
        return None;
    }
    match module.get_string(op.name) {
        "cf.assert" if !op.operands.is_empty() => {
            Some(
                panic_form(w, ctx, module, op, "cf.assert ", 1)
                    .and_then(|()| w.write_extra_attrs(ctx, module, op.attrs, &["msg", "labels"], " ")),
            )
        }
        "cf.panic" => Some(
            panic_form(w, ctx, module, op, "cf.panic", 0)
                .and_then(|()| w.write_extra_attrs(ctx, module, op.attrs, &["msg", "labels"], " ")),
        ),
        "cf.br" if op.operands.is_empty() && op.successors.len() == 1 => Some((|| {
            w.write_str("cf.br ")?;
            w.write_successor(ctx, module, &op.successors[0])
        })()),
        "cf.cond_br" if op.operands.len() == 1 && op.successors.len() == 2 => Some((|| {
            w.write_str("cf.cond_br ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(", ")?;
            w.write_successor(ctx, module, &op.successors[0])?;
            w.write_str(", ")?;
            w.write_successor(ctx, module, &op.successors[1])
        })()),
        "cf.switch" if op.operands.len() == 1 => switch(w, ctx, module, op),
        _ => None,
    }
}

fn switch(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let key = module.keys.case_values;
    let values = match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            match ctx.get_attr(*v)? {
                AttrValue::List(values, _) => values.clone(),
                _ => return None,
            }
        }
        _ => return None,
    };
    if op.successors.len() != values.len() + 1 {
        return None;
    }
    Some((|| {
        w.write_str("cf.switch ")?;
        w.write_uses(module, &op.operands)?;
        w.write_str(" : ")?;
        w.write_type(ctx, module, module.value(op.operands[0].value).ty)?;
        w.write_str(", [default: ")?;
        w.write_successor(ctx, module, &op.successors[0])?;
        for (value, successor) in values.iter().zip(&op.successors[1..]) {
            w.write_str(", ")?;
            // the case value is written without its type: the flag has it
            match value {
                AttrValue::Typed { value, .. } => match ctx.get_attr(*value) {
                    Some(v) => w.write_attr_value(ctx, module, v, true)?,
                    None => {}
                },
                other => w.write_attr_value(ctx, module, other, true)?,
            }
            w.write_str(": ")?;
            w.write_successor(ctx, module, successor)?;
        }
        w.write_str("]")
    })())
}

fn attr_strings(ctx: &Context, module: &Module, op: &Op, key: &str) -> Vec<String> {
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) else {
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
            .filter_map(|v| match v {
                AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// `cf.assert %ok, "msg {%x}" label part "text"` and `cf.panic "msg"`: `first` is the position of the first operand a template holds.
pub(crate) fn panic_form(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
    head: &str,
    first: usize,
) -> fmt::Result {
    w.write_str(head)?;
    if first == 1 {
        w.write_uses(module, &op.operands[..1])?;
        w.write_str(", ")?;
    } else {
        w.write_str(" ")?;
    }
    let mut taken = first;
    let message = attr_strings(ctx, module, op, "msg")
        .pop()
        .unwrap_or_default();
    template(w, module, op, &message, &mut taken)?;
    for pair in attr_strings(ctx, module, op, "labels").chunks(2) {
        if let [part, text] = pair {
            write!(w, " label {part} ")?;
            template(w, module, op, text, &mut taken)?;
        }
    }
    Ok(())
}

/// A template in the text of the IR: a plain string when it has no values or parts of the source, else a format string with the operands it takes (from
/// `taken` on) written in its placeholders.
fn template(
    w: &mut Writer<'_>,
    module: &Module,
    op: &Op,
    text: &str,
    taken: &mut usize,
) -> fmt::Result {
    let Ok(template) = Template::parse(text) else {
        // (not a template: written as a plain string — `{` and `}` need no escaping)
        return write!(
            w,
            "\"{}\"",
            text.replace('\\', "\\\\").replace('"', "\\\"")
        );
    };
    let escape_plain = |text: &str| {
        let mut out = String::new();
        for c in text.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\t' => out.push_str("\\t"),
                c => out.push(c),
            }
        }
        out
    };
    let escape_format = |text: &str| {
        let mut out = String::new();
        for c in text.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\t' => out.push_str("\\t"),
                '{' => out.push_str("{{"),
                '}' => out.push_str("}}"),
                c => out.push(c),
            }
        }
        out
    };
    if template.pieces.iter().all(|p| matches!(p, Piece::Text(_))) {
        let text: String = template
            .pieces
            .iter()
            .map(|p| {
                if let Piece::Text(t) = p {
                    t.as_str()
                } else {
                    ""
                }
            })
            .collect();
        return write!(w, "\"{}\"", escape_plain(&text));
    }
    w.write_str("f\"")?;
    for piece in &template.pieces {
        match piece {
            Piece::Text(text) => w.write_str(&escape_format(text))?,
            Piece::Capture(name) => write!(w, "{{{name}:src}}")?,
            Piece::Value(spec) => {
                w.write_str("{")?;
                let count = spec.operands();
                let end = (*taken + count).min(op.operands.len());
                if count == 2 {
                    w.write_str("(")?;
                }
                for (at, value) in op.operands[(*taken).min(end)..end].iter().enumerate() {
                    if at != 0 {
                        w.write_str(", ")?;
                    }
                    w.write_uses(module, std::slice::from_ref(value))?;
                }
                if count == 2 {
                    w.write_str(")")?;
                }
                *taken += count;
                match spec {
                    Spec::Default => {}
                    Spec::Unsigned => w.write_str(":u")?,
                    Spec::Hex => w.write_str(":x")?,
                    Spec::Binary => w.write_str(":b")?,
                    Spec::Octal => w.write_str(":o")?,
                    Spec::Exp => w.write_str(":e")?,
                    Spec::Str => w.write_str(":str")?,
                }
                w.write_str("}")?;
            }
        }
    }
    w.write_str("\"")
}
