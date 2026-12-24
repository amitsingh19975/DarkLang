//! `cf` in the VM: branches.

use crate::{
    parser::ir::ids::OpId,
    vm::{Flow, VmFrame},
};

use super::CfOp;

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    Ok(Some(match frame.op_id() {
        CfOp::BR => frame.jump(op, 0)?,
        CfOp::COND_BR => {
            let taken = frame.operand(op, 0)?.int()? != 0;
            frame.jump(op, if taken { 0 } else { 1 })?
        }
        // the default successor is first, then one for each of `case_values`; a value is compared at the width of the flag
        CfOp::SWITCH => {
            let ty = frame.operand_type(op, 0)?;
            let bits = frame.int_bits(ty)?;
            let mask = |n: i64| if bits >= 64 { n } else { n & ((1i64 << bits) - 1) };
            let flag = mask(frame.operand(op, 0)?.int()?);
            let cases = match frame.attr(op, "case_values") {
                Some(crate::parser::ir::attr::AttrValue::List(values, _)) => values.clone(),
                _ => Vec::new(),
            };
            let taken = cases
                .iter()
                .position(|c| frame.int_of(c).is_some_and(|n| mask(n) == flag));
            frame.jump(op, taken.map_or(0, |i| i + 1))?
        }
        CfOp::ASSERT => assert(frame, op)?,
        CfOp::PANIC => return Err(panic(frame, op, 0)),
        _ => return Ok(None),
    }))
}

/// Goes on when the first operand is true, else traps with the op's message: `cf.assert` and the `contract` clauses.
pub(crate) fn assert(frame: &mut VmFrame<'_>, op: OpId) -> Result<Flow, String> {
    if frame.operand(op, 0)?.int()? != 0 {
        return Ok(Flow::Next);
    }
    Err(panic(frame, op, 1))
}

/// The failure of a `cf.panic` or a `cf.assert` that failed: the message is rendered from the values the op names, and the report (with the parts of the
/// source it marks) goes with the failure.
fn panic(frame: &mut VmFrame<'_>, op: OpId, first: usize) -> String {
    use crate::parser::ir::{
        attr::AttrValue,
        template::{Spec, Template},
    };
    let (ctx, module) = (frame.ctx, frame.module);
    // every template's values, in order; a string is read from memory (checked, when the heap checks)
    let text = |key: &str| -> Vec<String> {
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
    let mut specs = Vec::new();
    let labels = text("labels");
    for t in text("msg")
        .into_iter()
        .chain(labels.chunks(2).filter_map(|p| p.get(1).cloned()))
    {
        if let Ok(template) = Template::parse(&t) {
            specs.extend(template.value_specs());
        }
    }
    let mut args = Vec::new();
    let mut at = first;
    for spec in specs {
        let arg = if spec == Spec::Str {
            let (pointer, length) = (frame.operand(op, at), frame.operand(op, at + 1));
            match (pointer.and_then(|v| v.int()), length.and_then(|v| v.int())) {
                (Ok(p), Ok(n)) => Some(crate::parser::ir::template::Arg::Str(
                    frame
                        .vm
                        .read_message_string(p as u64 as usize, n as u64 as usize),
                )),
                _ => None,
            }
        } else {
            let value = frame.operand(op, at);
            let ty = frame.operand_type(op, at);
            match (value, ty) {
                (Ok(v), Ok(t)) => crate::vm::panic::arg_of(ctx, module, t, &v),
                _ => None,
            }
        };
        at += spec.operands();
        args.push(arg.unwrap_or(crate::parser::ir::template::Arg::Str("{?}".into())));
    }
    let report = crate::vm::panic::build_report(ctx, module, op, &args);
    let message = report.message.clone();
    crate::vm::panic::set_pending(report);
    message
}
