//! Executing the `memref` and `tensor` ops.

use std::{cell::RefCell, rc::Rc};

use crate::parser::ir::{ids::TypeId, op::Op};

use super::{
    Frame, Interpreter, Result, Trap,
    value::{
        Aggregate, Buffer, MemrefValue, Value, checked_len, element_type, filled, offset,
        scalar_zero, static_dims,
    },
};

/// A position given as an `index` value. A negative one is out of bounds, not a wrapped one.
fn to_usize(v: &Value, size: usize) -> Result<usize> {
    match v.as_i128() {
        Some(n) if n >= 0 && n <= usize::MAX as i128 => Ok(n as usize),
        Some(_) => Err(Trap::OutOfBounds { index: usize::MAX, size }),
        None => Err(Trap::Type("an index that is not an integer".into())),
    }
}

fn indices(dims: &[usize], vals: &[Value]) -> Result<Vec<usize>> {
    if dims.len() != vals.len() {
        return Err(Trap::Type("wrong number of indices".into()));
    }
    vals.iter().zip(dims).map(|(v, &d)| to_usize(v, d)).collect()
}

impl Interpreter<'_> {
    /// The runtime shape of an allocation: the type's fixed dimensions, with each `?` taken from
    /// the next operand.
    fn alloc_dims(&self, ty: TypeId, sizes: &[Value]) -> Result<Vec<usize>> {
        let fixed = static_dims(self.ctx, ty).ok_or_else(|| Trap::Type("an allocation of a non-shaped type".into()))?;
        let mut next = sizes.iter();
        fixed
            .into_iter()
            .map(|d| match d {
                Some(n) => Ok(n),
                None => {
                    let v = next.next().ok_or_else(|| Trap::Type("a missing dynamic size".into()))?;
                    to_usize(v, usize::MAX)
                }
            })
            .collect()
    }

    fn memref_of(&self, v: &Value) -> Result<MemrefValue> {
        match v {
            Value::Memref(m) => {
                if m.buf.borrow().freed {
                    Err(Trap::UseAfterFree)
                } else {
                    Ok(m.clone())
                }
            }
            _ => Err(Trap::Type("a memref operand that is not a memref".into())),
        }
    }

    fn aggregate_of(&self, v: &Value) -> Result<Rc<Aggregate>> {
        match v {
            Value::Aggregate(a) => Ok(a.clone()),
            _ => Err(Trap::Type("a tensor operand that is not a tensor".into())),
        }
    }

    fn result_type(&self, op: &Op) -> Result<TypeId> {
        op.results
            .first()
            .map(|(v, _)| self.module.value(*v).ty)
            .ok_or_else(|| Trap::Type("an op without a result".into()))
    }

    /// A cast only changes how much of the shape the type knows; the shape itself must agree.
    fn check_cast_shape(&self, ty: TypeId, dims: &[usize]) -> Result<()> {
        let fixed = static_dims(self.ctx, ty).ok_or_else(|| Trap::Type("a cast to a non-shaped type".into()))?;
        let agrees = fixed.len() == dims.len()
            && fixed.iter().zip(dims).all(|(f, d)| f.map_or(true, |f| f == *d));
        if agrees {
            Ok(())
        } else {
            Err(Trap::Type("a cast to a shape the value does not have".into()))
        }
    }

    pub(crate) fn exec_memory(&mut self, frame: &mut Frame, op: &Op, name: &str) -> Result<()> {
        let vals = self.operands(frame, op)?;
        let results: Vec<Value> = match name {
            "memref.alloc" | "memref.alloca" => {
                let ty = self.result_type(op)?;
                let dims = self.alloc_dims(ty, &vals)?;
                let n = checked_len(&dims)?;
                let zero = scalar_zero(self.ctx, element_type(self.ctx, ty))?;
                vec![Value::Memref(MemrefValue {
                    buf: Rc::new(RefCell::new(Buffer {
                        elems: vec![zero; n],
                        freed: false,
                    })),
                    dims,
                })]
            }
            "memref.dealloc" => {
                let m = self.memref_of(&vals[0])?;
                m.buf.borrow_mut().freed = true;
                vec![]
            }
            "memref.load" => {
                let m = self.memref_of(&vals[0])?;
                let at = offset(&m.dims, &indices(&m.dims, &vals[1..])?)?;
                let v = m.buf.borrow().elems[at].clone();
                vec![v]
            }
            "memref.store" => {
                let m = self.memref_of(&vals[1])?;
                let at = offset(&m.dims, &indices(&m.dims, &vals[2..])?)?;
                m.buf.borrow_mut().elems[at] = vals[0].clone();
                vec![]
            }
            "memref.dim" => {
                let m = self.memref_of(&vals[0])?;
                let i = to_usize(&vals[1], m.dims.len())?;
                let d = *m.dims.get(i).ok_or(Trap::OutOfBounds { index: i, size: m.dims.len() })?;
                vec![Value::index(d as i64)]
            }
            "memref.cast" => {
                let m = self.memref_of(&vals[0])?;
                self.check_cast_shape(self.result_type(op)?, &m.dims)?;
                vec![Value::Memref(m)]
            }
            "memref.copy" => {
                let (src, dst) = (self.memref_of(&vals[0])?, self.memref_of(&vals[1])?);
                if src.dims != dst.dims {
                    return Err(Trap::Type("a copy between buffers of different shapes".into()));
                }
                // the buffers may be one and the same
                let data = src.buf.borrow().elems.clone();
                dst.buf.borrow_mut().elems = data;
                vec![]
            }

            "tensor.empty" => {
                let ty = self.result_type(op)?;
                let dims = self.alloc_dims(ty, &vals)?;
                vec![filled(dims, scalar_zero(self.ctx, element_type(self.ctx, ty))?)?]
            }
            "tensor.extract" => {
                let t = self.aggregate_of(&vals[0])?;
                let at = offset(&t.dims, &indices(&t.dims, &vals[1..])?)?;
                vec![t.elems[at].clone()]
            }
            "tensor.insert" => {
                let t = self.aggregate_of(&vals[1])?;
                let at = offset(&t.dims, &indices(&t.dims, &vals[2..])?)?;
                let mut copy = (*t).clone();
                copy.elems[at] = vals[0].clone();
                vec![Value::Aggregate(Rc::new(copy))]
            }
            "tensor.splat" => {
                let ty = self.result_type(op)?;
                let dims = self.alloc_dims(ty, &[])?;
                vec![filled(dims, vals[0].clone())?]
            }
            "tensor.from_elements" => {
                let ty = self.result_type(op)?;
                let dims = self.alloc_dims(ty, &[])?;
                if checked_len(&dims)? != vals.len() {
                    return Err(Trap::Type("from_elements with the wrong number of elements".into()));
                }
                vec![Value::Aggregate(Rc::new(Aggregate { dims, elems: vals }))]
            }
            "tensor.dim" => {
                let t = self.aggregate_of(&vals[0])?;
                let i = to_usize(&vals[1], t.dims.len())?;
                let d = *t.dims.get(i).ok_or(Trap::OutOfBounds { index: i, size: t.dims.len() })?;
                vec![Value::index(d as i64)]
            }
            "tensor.cast" => {
                let t = self.aggregate_of(&vals[0])?;
                self.check_cast_shape(self.result_type(op)?, &t.dims)?;
                vec![Value::Aggregate(t)]
            }
            other => return Err(Trap::Unsupported(format!("the op {other}"))),
        };
        self.set_results(frame, op, results)
    }
}
