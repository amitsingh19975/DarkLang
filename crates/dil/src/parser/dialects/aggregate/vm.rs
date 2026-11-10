//! `struct` in the VM: a struct value is its fields in declared order (a memref descriptor is one).

use std::sync::Arc;

use crate::{
    parser::ir::{attr::AttrValue, ids::OpId, types::Type},
    vm::{Flow, Value, VmFrame},
};

/// Where the field named by the op's `field` attribute is, among the fields of the struct type of operand `at`.
fn position(frame: &VmFrame<'_>, op: OpId, at: usize) -> Result<usize, String> {
    let ty = frame.operand_type(op, at)?;
    // an array: its elements are the fields, named by position
    if let Some(Type::Array { .. }) = frame.ctx.get_type(ty.base()) {
        return match frame.attr(op, "field") {
            Some(AttrValue::Str(s, _)) => frame
                .module
                .get_string(*s)
                .parse()
                .map_err(|_| "an index that is not a number".to_owned()),
            _ => Err("no index".into()),
        };
    }
    let ty = frame.ctx.get_type(ty.base()).cloned();
    let Some(Type::Aggregate { fields, .. }) = ty else {
        return Err("not a struct".into());
    };
    let wanted = match frame.attr(op, "field") {
        Some(AttrValue::Str(s, _)) => *s,
        _ => return Err("no field".into()),
    };
    fields
        .iter()
        .position(|f| f.name == wanted)
        .ok_or_else(|| "an unknown field".to_owned())
}

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    match frame.op_name() {
        "struct.make" | "array.make" => {
            let fields = frame.operands(op)?;
            frame.set(op, 0, Value::Struct(Arc::new(fields)))?;
        }
        "struct.extract" | "array.extract" => {
            let Value::Struct(fields) = frame.operand(op, 0)? else {
                return Err("not a struct value".into());
            };
            let at = position(frame, op, 0)?;
            frame.set(
                op,
                0,
                fields.get(at).cloned().ok_or("a field out of range")?,
            )?;
        }
        "struct.insert" | "array.insert" => {
            let value = frame.operand(op, 0)?;
            let Value::Struct(fields) = frame.operand(op, 1)? else {
                return Err("not a struct value".into());
            };
            let at = position(frame, op, 1)?;
            let mut fields = (*fields).clone();
            *fields.get_mut(at).ok_or("a field out of range")? = value;
            frame.set(op, 0, Value::Struct(Arc::new(fields)))?;
        }
        "struct.unpack" => {
            let Value::Struct(fields) = frame.operand(op, 0)? else {
                return Err("not a struct value".into());
            };
            for (i, field) in fields.iter().enumerate() {
                frame.set(op, i, field.clone())?;
            }
        }
        _ => return Ok(None),
    }
    Ok(Some(Flow::Next))
}
