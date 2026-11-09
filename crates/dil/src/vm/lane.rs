//! Elementwise ops: an op on vectors is the op on every lane, with the element types of the lanes. A scalar operand (the condition of a `select`)
//! goes to every lane. Dialects give a kernel for one lane (or one scalar) and this runs it over the shapes.

use super::{
    Value, VmFrame,
    memory::{lanes, make_vector},
};
use crate::parser::ir::ids::{OpId, TypeId};

/// One lane of an op (or the whole op, for scalars): the operands, their types and the result type, all of elements.
pub struct Lane {
    pub operands: Vec<Value>,
    pub types: Vec<TypeId>,
    pub result: TypeId,
}

impl Lane {
    pub fn v(&self, i: usize) -> Result<Value, String> {
        self.operands
            .get(i)
            .cloned()
            .ok_or_else(|| format!("operand {i} is missing"))
    }

    pub fn ty(&self, i: usize) -> TypeId {
        self.types[i]
    }
}

/// Runs `kernel` on the op's operands: once for scalars, once per lane for vectors (any rank, scalable or not). `None` when the kernel has no
/// interpretation of the op.
pub fn elementwise(
    frame: &VmFrame<'_>,
    op: OpId,
    kernel: &dyn Fn(&Lane) -> Result<Option<Value>, String>,
) -> Result<Option<Value>, String> {
    let operands = frame.operands(op)?;
    let types: Vec<TypeId> = (0..operands.len())
        .map(|i| frame.operand_type(op, i))
        .collect::<Result<_, _>>()?;
    let result = frame.result_type(op, 0)?;
    let shape = types
        .iter()
        .chain([&result])
        .find_map(|t| lanes(frame.ctx, *t));
    let Some((n, _)) = shape else {
        return kernel(&Lane {
            operands,
            types,
            result,
        });
    };
    let element = |t: TypeId| lanes(frame.ctx, t).map_or(t, |(_, e)| e);
    let (element_types, element_result) = (
        types.iter().map(|t| element(*t)).collect::<Vec<_>>(),
        element(result),
    );
    let all_lanes: Vec<Option<Vec<Value>>> = operands.iter().map(|v| v.lanes()).collect();
    let mut out = Vec::with_capacity(n);
    for lane in 0..n {
        let picked = operands
            .iter()
            .zip(&all_lanes)
            .map(|(v, items)| match items {
                Some(items) => items
                    .get(lane)
                    .cloned()
                    .ok_or_else(|| "a vector with too few lanes".to_owned()),
                None => Ok(v.clone()),
            })
            .collect::<Result<Vec<_>, _>>()?;
        match kernel(&Lane {
            operands: picked,
            types: element_types.clone(),
            result: element_result,
        })? {
            Some(v) => out.push(v),
            None => return Ok(None),
        }
    }
    Ok(Some(make_vector(frame.ctx, result, out)))
}
