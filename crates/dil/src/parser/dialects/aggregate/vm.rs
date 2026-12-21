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
    let Some(Type::Struct { fields, .. }) = ty else {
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

use super::AggregateOp;

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    match frame.op_id() {
        AggregateOp::STRUCT_MAKE | AggregateOp::ARRAY_MAKE => {
            let fields = frame.operands(op)?;
            frame.set(op, 0, Value::Struct(Arc::new(fields)))?;
        }
        AggregateOp::STRUCT_EXTRACT | AggregateOp::ARRAY_EXTRACT => {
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
        AggregateOp::STRUCT_INSERT | AggregateOp::ARRAY_INSERT => {
            let value = frame.operand(op, 0)?;
            let Value::Struct(fields) = frame.operand(op, 1)? else {
                return Err("not a struct value".into());
            };
            let at = position(frame, op, 1)?;
            let mut fields = (*fields).clone();
            *fields.get_mut(at).ok_or("a field out of range")? = value;
            frame.set(op, 0, Value::Struct(Arc::new(fields)))?;
        }
        AggregateOp::STRUCT_UNPACK => {
            let Value::Struct(fields) = frame.operand(op, 0)? else {
                return Err("not a struct value".into());
            };
            for (i, field) in fields.iter().enumerate() {
                frame.set(op, i, field.clone())?;
            }
        }
        AggregateOp::LAYOUT_SIZE_OF => {
            let Some(AttrValue::Type(ty, _)) = frame.attr(op, "type") else {
                return Err("layout.size_of has no `type` attribute".into());
            };
            let layout = crate::parser::ir::layout::layout_of(frame.module, frame.ctx, *ty)
                .ok_or("layout.size_of: type has no static layout")?;
            frame.set(op, 0, Value::Int(layout.size as i64))?;
        }
        AggregateOp::LAYOUT_ALIGN_OF => {
            let Some(AttrValue::Type(ty, _)) = frame.attr(op, "type") else {
                return Err("layout.align_of has no `type` attribute".into());
            };
            let layout = crate::parser::ir::layout::layout_of(frame.module, frame.ctx, *ty)
                .ok_or("layout.align_of: type has no static layout")?;
            frame.set(op, 0, Value::Int(layout.align as i64))?;
        }
        AggregateOp::LAYOUT_OFFSET_OF => {
            let Some(AttrValue::Type(ty, _)) = frame.attr(op, "type") else {
                return Err("layout.offset_of has no `type` attribute".into());
            };
            let offsets = crate::parser::ir::layout::field_offsets(frame.module, frame.ctx, *ty)
                .ok_or("layout.offset_of: type has no field layout")?;
            let idx = match frame.attr(op, "field") {
                Some(AttrValue::Str(s, _)) => {
                    let fname = frame.module.get_string(*s);
                    if let Ok(i) = fname.parse::<usize>() {
                        i
                    } else if let Some(Type::Struct { fields, .. }) = frame.ctx.get_type(ty.base()) {
                        fields
                            .iter()
                            .position(|f| f.name == *s)
                            .ok_or_else(|| format!("layout.offset_of: unknown field `{fname}`"))?
                    } else {
                        return Err("layout.offset_of: not a struct".into());
                    }
                }
                _ => return Err("layout.offset_of has no `field` attribute".into()),
            };
            let off = offsets.get(idx).copied().ok_or("layout.offset_of: field out of range")?;
            frame.set(op, 0, Value::Int(off as i64))?;
        }
        AggregateOp::LAYOUT_CACHE_LINE => {
            let v = frame.module.target.cache_line_bytes() as i64;
            frame.set(op, 0, Value::Int(v))?;
        }
        AggregateOp::LAYOUT_CACHE_PAD => {
            let v = frame.module.target.false_sharing_bytes() as i64;
            frame.set(op, 0, Value::Int(v))?;
        }
        AggregateOp::LAYOUT_CACHE_SIZE => {
            let level = match frame.attr(op, "level") {
                Some(AttrValue::Int(id, _)) => frame.module.get_int(*id).and_then(|n| u64::try_from(n).ok()),
                Some(AttrValue::Typed { value, .. }) => match frame.ctx.get_attr(*value) {
                    Some(AttrValue::Int(id, _)) => frame.module.get_int(*id).and_then(|n| u64::try_from(n).ok()),
                    _ => None,
                },
                _ => None,
            }
            .ok_or("layout.cache_size has no `level` attribute")?;
            let size = frame
                .module
                .target
                .cache_levels()
                .iter()
                .find(|l| u64::from(l.level) == level)
                .map_or(0, |l| l.size) as i64;
            frame.set(op, 0, Value::Int(size))?;
        }
        _ => return Ok(None),
    }
    Ok(Some(Flow::Next))
}
