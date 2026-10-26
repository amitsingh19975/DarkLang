//! Executing ops: `arith`, `func`, `cf` and `scf`. The memory ops are in `memory.rs`.

use std::rc::Rc;

use dark_lang_common::value_store::StringLiteralId;
use rug::Integer;

use crate::parser::{
    dialects::arith::{OpClass, classify},
    ir::{
        attr::{AttrValue, DenseData, ElemKind},
        dense::{unpack_float, unpack_int},
        ids::{OpId, TypeId},
        op::{Op, Successor},
        types::{FloatKind, Type},
    },
};

use super::{
    Exit, Flow, Frame, Interpreter, Result, Trap,
    arith::{binary_float, binary_int, cast, cmpf, cmpi, negf},
    value::{Aggregate, Value, element_type, scalar_zero, static_dims},
};

/// Applies `f` to each element of an aggregate (or to a scalar).
pub(crate) fn map1(a: &Value, f: &mut dyn FnMut(&Value) -> Result<Value>) -> Result<Value> {
    match a {
        Value::Aggregate(x) => {
            let elems = x.elems.iter().map(|e| f(e)).collect::<Result<Vec<_>>>()?;
            Ok(Value::Aggregate(Rc::new(Aggregate {
                dims: x.dims.clone(),
                elems,
            })))
        }
        other => f(other),
    }
}

/// Applies `f` to matching elements of two aggregates of one shape (or to two scalars).
pub(crate) fn zip2(
    a: &Value,
    b: &Value,
    f: &mut dyn FnMut(&Value, &Value) -> Result<Value>,
) -> Result<Value> {
    match (a, b) {
        (Value::Aggregate(x), Value::Aggregate(y)) => {
            if x.dims != y.dims {
                return Err(Trap::Type("operands of different shapes".into()));
            }
            let elems = x
                .elems
                .iter()
                .zip(&y.elems)
                .map(|(p, q)| f(p, q))
                .collect::<Result<Vec<_>>>()?;
            Ok(Value::Aggregate(Rc::new(Aggregate {
                dims: x.dims.clone(),
                elems,
            })))
        }
        (Value::Aggregate(_), _) | (_, Value::Aggregate(_)) => {
            Err(Trap::Type("a shaped operand with a scalar one".into()))
        }
        _ => f(a, b),
    }
}

impl Interpreter<'_> {
    pub(crate) fn exec(&mut self, id: OpId, frame: &mut Frame) -> Result<Flow> {
        self.burn()?;
        let module = self.module;
        let op = module.op(id);
        let name = module.get_string(op.name);
        match name {
            n if n.starts_with("arith.") => {
                self.exec_arith(frame, op, n)?;
                Ok(Flow::Next)
            }
            n if n.starts_with("memref.") || n.starts_with("tensor.") => {
                self.exec_memory(frame, op, n)?;
                Ok(Flow::Next)
            }
            // definitions are not executed where they appear
            "func.func" | "builtin.module" => Ok(Flow::Next),
            "func.return" => Ok(Flow::Exit(Exit::Return(self.operands(frame, op)?))),
            "func.call" => {
                let callee = self.callee(id, op)?;
                let args = self.operands(frame, op)?;
                let results = self.call(callee, args)?;
                self.set_results(frame, op, results)?;
                Ok(Flow::Next)
            }
            "cf.br" => self.branch(frame, op.successors.first()),
            "cf.cond_br" => {
                let cond = self.operand(frame, op, 0)?.as_bool().ok_or_else(|| Trap::Type("a condition that is not an i1".into()))?;
                self.branch(frame, op.successors.get(if cond { 0 } else { 1 }))
            }
            "cf.switch" => {
                let flag = self.operand(frame, op, 0)?;
                let (bits, raw) = match flag {
                    Value::Int { bits, value } => (bits, value),
                    _ => return Err(Trap::Type("a switch on a non-integer".into())),
                };
                let cases = match self.attr(op, "case_values") {
                    Some(AttrValue::List(v, _)) => v,
                    _ => Vec::new(),
                };
                let mut target = 0;
                for (i, case) in cases.iter().enumerate() {
                    if self.case_value(case, bits)? == raw {
                        target = i + 1;
                        break;
                    }
                }
                self.branch(frame, op.successors.get(target))
            }
            "affine.apply" => {
                let vals = self.operands(frame, op)?;
                let result = self.affine_apply(op, &vals)?;
                self.set_results(frame, op, vec![result])?;
                Ok(Flow::Next)
            }
            "affine.for" => self.exec_affine_for(frame, op),
            "affine.yield" => Ok(Flow::Exit(Exit::Yield(self.operands(frame, op)?))),
            "scf.yield" => Ok(Flow::Exit(Exit::Yield(self.operands(frame, op)?))),
            "scf.condition" => {
                let mut values = self.operands(frame, op)?;
                if values.is_empty() {
                    return Err(Trap::Type("scf.condition without a condition".into()));
                }
                let cond = values.remove(0).as_bool().ok_or_else(|| Trap::Type("a condition that is not an i1".into()))?;
                Ok(Flow::Exit(Exit::Condition(cond, values)))
            }
            "scf.if" => self.exec_if(frame, op),
            "scf.for" => self.exec_for(frame, op),
            "scf.while" => self.exec_while(frame, op),
            other => Err(Trap::Unsupported(format!("the op {other}"))),
        }
    }

    fn branch(&self, frame: &Frame, successor: Option<&Successor>) -> Result<Flow> {
        let s = successor.ok_or_else(|| Trap::Type("a branch without a target".into()))?;
        let args = s
            .args
            .iter()
            .map(|u| self.get(frame, u.value))
            .collect::<Result<Vec<_>>>()?;
        Ok(Flow::Branch(s.block, args))
    }

    /// A `case_values` entry, as bits of the flag's width.
    fn case_value(&self, case: &AttrValue, bits: u32) -> Result<u128> {
        let inner = match case {
            AttrValue::Typed { value, .. } => self.ctx.get_attr(*value).cloned(),
            other => Some(other.clone()),
        };
        match inner {
            Some(AttrValue::Int(id, _)) => {
                let n = self.module.integer(id).ok_or_else(|| Trap::Type("a missing integer".into()))?;
                Ok(Value::int(bits, n.to_i128().unwrap_or(0)).as_u128().unwrap_or(0))
            }
            _ => Err(Trap::Type("a switch case that is not an integer".into())),
        }
    }

    // MARK: arith

    fn exec_arith(&mut self, frame: &mut Frame, op: &Op, name: &str) -> Result<()> {
        let class = classify(name).ok_or_else(|| Trap::Unsupported(format!("the op {name}")))?;
        if class == OpClass::Constant {
            let v = self.constant(op)?;
            return self.set_results(frame, op, vec![v]);
        }
        let vals = self.operands(frame, op)?;
        let arg = |i: usize| vals.get(i).ok_or_else(|| Trap::Type(format!("{name}: missing operand")));
        let result = match class {
            OpClass::Constant => unreachable!(),
            OpClass::IntBinary => zip2(arg(0)?, arg(1)?, &mut |a, b| binary_int(name, a, b))?,
            OpClass::FloatBinary => zip2(arg(0)?, arg(1)?, &mut |a, b| binary_float(name, a, b))?,
            OpClass::FloatUnary => map1(arg(0)?, &mut |a| negf(a))?,
            OpClass::CmpI | OpClass::CmpF => {
                let pred = match self.attr(op, "predicate") {
                    Some(AttrValue::Str(s, _)) => self.module.get_string(s),
                    _ => return Err(Trap::Type("a comparison without a predicate".into())),
                };
                if class == OpClass::CmpI {
                    zip2(arg(0)?, arg(1)?, &mut |a, b| cmpi(pred, a, b))?
                } else {
                    zip2(arg(0)?, arg(1)?, &mut |a, b| cmpf(pred, a, b))?
                }
            }
            OpClass::Select => select(arg(0)?, arg(1)?, arg(2)?)?,
            OpClass::Cast(_) => {
                let result_ty = self.module.value(op.results[0].0).ty;
                let dst = self
                    .ctx
                    .get_type(element_type(self.ctx, result_ty).base())
                    .cloned()
                    .ok_or_else(|| Trap::Type("a cast to an unknown type".into()))?;
                map1(arg(0)?, &mut |a| cast(name, a, &dst))?
            }
        };
        self.set_results(frame, op, vec![result])
    }

    /// `arith.constant`: a typed literal, a boolean or `dense` data.
    fn constant(&self, op: &Op) -> Result<Value> {
        let value = self
            .attr(op, "value")
            .ok_or_else(|| Trap::Type("a constant without a value".into()))?;
        match value {
            AttrValue::Typed { value, ty, .. } => {
                let inner = self.ctx.get_attr(value).cloned().ok_or_else(|| Trap::Type("a missing literal".into()))?;
                self.scalar_of(&inner, ty)
            }
            AttrValue::Bool(b, _) => Ok(Value::boolean(b)),
            AttrValue::Dense { ty, data, .. } => self.dense_value(ty, &data),
            other => Err(Trap::Unsupported(format!("a constant of kind {other:?}"))),
        }
    }

    /// A literal as a scalar of type `ty`.
    fn scalar_of(&self, lit: &AttrValue, ty: TypeId) -> Result<Value> {
        let t = self.ctx.get_type(ty.base()).cloned();
        match (lit, t) {
            (AttrValue::Int(id, _), Some(Type::Integer(bits))) if bits <= 128 => {
                let n: Integer = self.module.integer(*id).cloned().ok_or_else(|| Trap::Type("a missing integer".into()))?;
                Ok(Value::int(bits, n.to_i128().unwrap_or_else(|| n.to_u128_wrapping() as i128)))
            }
            (AttrValue::Int(id, _), Some(Type::Index)) => {
                let n = self.module.integer(*id).and_then(|n| n.to_i64()).unwrap_or(0);
                Ok(Value::index(n))
            }
            (AttrValue::Real(id, _), Some(Type::Float(kind))) => {
                let r = self.module.real(*id).ok_or_else(|| Trap::Type("a missing float".into()))?;
                let v = crate::parser::convert::attrs::real_to_f64(r);
                match kind {
                    FloatKind::F32 => Ok(Value::F32(v as f32)),
                    FloatKind::F64 => Ok(Value::F64(v)),
                    _ => Err(Trap::Unsupported("this float width".into())),
                }
            }
            (AttrValue::Bool(b, _), Some(Type::Integer(1))) => Ok(Value::boolean(*b)),
            _ => Err(Trap::Unsupported("this constant".into())),
        }
    }

    /// `dense` data of a shaped type as an aggregate.
    fn dense_value(&self, ty: TypeId, data: &DenseData) -> Result<Value> {
        let dims: Vec<usize> = static_dims(self.ctx, ty)
            .and_then(|d| d.into_iter().collect())
            .ok_or_else(|| Trap::Unsupported("dense data of a dynamic shape".into()))?;
        let n = super::value::checked_len(&dims)?;
        let elem_ty = element_type(self.ctx, ty);
        let elems = match data {
            DenseData::Splat(v) => vec![self.scalar_of(v, elem_ty)?; n],
            DenseData::Packed { kind, bits, .. } => {
                let mut out = Vec::with_capacity(n);
                for i in 0..n as u64 {
                    out.push(match kind {
                        ElemKind::Int => Value::int(
                            self.ctx
                                .get_type(elem_ty.base())
                                .and_then(|t| match t {
                                    Type::Integer(b) => Some(*b),
                                    Type::Index => Some(64),
                                    _ => None,
                                })
                                .unwrap_or(*bits),
                            unpack_int(self.ctx, data, i).ok_or_else(|| Trap::Type("short dense data".into()))? as i128,
                        ),
                        ElemKind::Float => {
                            let v = unpack_float(self.ctx, data, i).ok_or_else(|| Trap::Type("short dense data".into()))?;
                            if *bits == 32 { Value::F32(v as f32) } else { Value::F64(v) }
                        }
                    });
                }
                out
            }
        };
        Ok(Value::Aggregate(Rc::new(Aggregate { dims, elems })))
    }

    // MARK: scf

    /// Runs a region that must yield, giving back what it yields.
    fn run_yielding(&mut self, frame: &mut Frame, region: crate::parser::ir::ids::RegionId, args: Vec<Value>) -> Result<std::result::Result<Vec<Value>, Exit>> {
        match self.run_region(region, args, frame)? {
            Exit::Yield(v) => Ok(Ok(v)),
            Exit::Fallthrough => Ok(Ok(Vec::new())),
            // `func.return` inside the region leaves the function
            other => Ok(Err(other)),
        }
    }

    fn exec_if(&mut self, frame: &mut Frame, op: &Op) -> Result<Flow> {
        let cond = self.operand(frame, op, 0)?.as_bool().ok_or_else(|| Trap::Type("a condition that is not an i1".into()))?;
        let region = if cond {
            op.regions.first()
        } else {
            op.regions.get(1)
        };
        let Some(&region) = region else {
            return Ok(Flow::Next);
        };
        match self.run_yielding(frame, region, Vec::new())? {
            Ok(values) => {
                self.set_results(frame, op, values)?;
                Ok(Flow::Next)
            }
            Err(exit) => Ok(Flow::Exit(exit)),
        }
    }

    /// `affine.apply`: the map evaluated on the dimensions then the symbols.
    fn affine_apply(&self, op: &Op, vals: &[Value]) -> Result<Value> {
        use crate::parser::dialects::affine::{AffineMapId, AffineStore};
        let Some(AttrValue::Dialect { payload, .. }) = self.attr(op, "map") else {
            return Err(Trap::Type("affine.apply without a map".into()));
        };
        let (_, id) = payload.to_u32s();
        let store = self.ctx.extension::<AffineStore>();
        let id = AffineMapId::new(id as i32);
        let map = store.map(id).clone();
        let numbers: Vec<i64> = vals
            .iter()
            .map(|v| v.as_i128().map(|n| n as i64).ok_or_else(|| Trap::Type("a non-integer affine operand".into())))
            .collect::<Result<_>>()?;
        let (dims, symbols) = numbers.split_at((map.dims as usize).min(numbers.len()));
        let out = store
            .eval_map(id, dims, symbols)
            .ok_or(Trap::Overflow("an affine expression"))?;
        out.first()
            .map(|&v| Value::index(v))
            .ok_or_else(|| Trap::Type("an affine map without results".into()))
    }

    /// `affine.for`: bounds are attributes (literals) or operands (lower first).
    fn exec_affine_for(&mut self, frame: &mut Frame, op: &Op) -> Result<Flow> {
        let literal = |key: &str| -> Option<i128> {
            let v = match self.attr(op, key)? {
                AttrValue::Typed { value, .. } => self.ctx.get_attr(value).cloned()?,
                other => other,
            };
            match v {
                AttrValue::Int(id, _) => self.module.integer(id).and_then(|n| n.to_i128()),
                _ => None,
            }
        };
        let mut operands = op.operands.iter();
        let mut next = |lit: Option<i128>| -> Result<i128> {
            match lit {
                Some(n) => Ok(n),
                None => {
                    let used = operands.next().ok_or_else(|| Trap::Type("a missing bound".into()))?;
                    self.get(frame, used.value)?
                        .as_i128()
                        .ok_or_else(|| Trap::Type("a bound that is not an integer".into()))
                }
            }
        };
        let (lb, ub) = (next(literal("lower_bound"))?, next(literal("upper_bound"))?);
        let step = literal("step").unwrap_or(1);
        if step <= 0 {
            return Err(Trap::BadArgs("affine.for needs a positive step".into()));
        }
        let region = *op.regions.first().ok_or_else(|| Trap::Type("affine.for without a body".into()))?;
        let mut i = lb;
        while i < ub {
            match self.run_yielding(frame, region, vec![Value::index(i as i64)])? {
                Ok(_) => {}
                Err(exit) => return Ok(Flow::Exit(exit)),
            }
            i = i.saturating_add(step);
        }
        Ok(Flow::Next)
    }

    fn exec_for(&mut self, frame: &mut Frame, op: &Op) -> Result<Flow> {
        let (lb, ub, step) = (
            self.operand(frame, op, 0)?,
            self.operand(frame, op, 1)?,
            self.operand(frame, op, 2)?,
        );
        let (Value::Int { bits, .. }, Some(ub), Some(step)) = (&lb, ub.as_i128(), step.as_i128()) else {
            return Err(Trap::Type("scf.for bounds that are not integers".into()));
        };
        let (bits, mut i) = (*bits, lb.as_i128().unwrap_or(0));
        if step <= 0 {
            return Err(Trap::BadArgs("scf.for needs a positive step".into()));
        }
        let mut carried: Vec<Value> = op.operands[3..]
            .iter()
            .map(|u| self.get(frame, u.value))
            .collect::<Result<_>>()?;
        let region = *op.regions.first().ok_or_else(|| Trap::Type("scf.for without a body".into()))?;
        while i < ub {
            let mut args = vec![Value::int(bits, i)];
            args.extend(carried.iter().cloned());
            match self.run_yielding(frame, region, args)? {
                Ok(values) => carried = values,
                Err(exit) => return Ok(Flow::Exit(exit)),
            }
            i = i.saturating_add(step);
        }
        self.set_results(frame, op, carried)?;
        Ok(Flow::Next)
    }

    fn exec_while(&mut self, frame: &mut Frame, op: &Op) -> Result<Flow> {
        let (Some(&before), Some(&after)) = (op.regions.first(), op.regions.get(1)) else {
            return Err(Trap::Type("scf.while needs two regions".into()));
        };
        let mut args = self.operands(frame, op)?;
        loop {
            match self.run_region(before, args, frame)? {
                Exit::Condition(true, values) => match self.run_yielding(frame, after, values)? {
                    Ok(next) => args = next,
                    Err(exit) => return Ok(Flow::Exit(exit)),
                },
                Exit::Condition(false, values) => {
                    self.set_results(frame, op, values)?;
                    return Ok(Flow::Next);
                }
                Exit::Return(v) => return Ok(Flow::Exit(Exit::Return(v))),
                other => return Err(Trap::Type(format!("a while condition region ended with {other:?}"))),
            }
        }
    }
}

/// `arith.select`: a scalar condition chooses a whole value, a shaped one chooses per element.
fn select(cond: &Value, a: &Value, b: &Value) -> Result<Value> {
    match cond {
        Value::Aggregate(c) => match (a, b) {
            (Value::Aggregate(x), Value::Aggregate(y)) if x.dims == c.dims && y.dims == c.dims => {
                let elems = c
                    .elems
                    .iter()
                    .zip(x.elems.iter().zip(&y.elems))
                    .map(|(c, (p, q))| {
                        c.as_bool()
                            .map(|c| if c { p.clone() } else { q.clone() })
                            .ok_or_else(|| Trap::Type("a select condition that is not an i1".into()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Value::Aggregate(Rc::new(Aggregate { dims: c.dims.clone(), elems })))
            }
            _ => Err(Trap::Type("select operands of the wrong shape".into())),
        },
        scalar => Ok(if scalar.as_bool().ok_or_else(|| Trap::Type("a select condition that is not an i1".into()))? {
            a.clone()
        } else {
            b.clone()
        }),
    }
}

#[allow(dead_code)]
fn _unused(_: StringLiteralId, _: Option<Value>) {
    let _ = scalar_zero;
}
