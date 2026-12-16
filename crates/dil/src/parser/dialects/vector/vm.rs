//! `vector` in the VM: a vector value is its lanes, flat in row-major order whatever its rank (a scalable vector at `memory::vscale()`).
//! Elementwise `arith` and `math` ops are interpreted by those dialects; this has every op of `vector`: `splat`, `broadcast` (a scalar, or a vector
//! whose dimensions line up with the last ones of the result, a dimension of 1 stretched), `extract`/`insert` (constant positions of any number of
//! leading dimensions), `extractelement`/`insertelement`, `shuffle`, `shape_cast`, `transpose` (any permutation), `reduction`, `fma` (fused, at the
//! precision of the type), `bitcast`, `load`/`store`, `transfer_read`/`transfer_write`, `create_mask`, `outerproduct`, `contract` and `print`.

use std::sync::Arc;

use crate::{
    parser::{
        dialects::arith::vm::apply,
        ir::{
            attr::AttrValue,
            ids::{OpId, TypeId},
            types::{Type, VecDim},
        },
    },
    vm::{
        Flow, Value, VmFrame,
        memory::{lanes, make_vector},
        num::float_kind,
        simd::{self, Simd},
    },
};

/// The integers of a list attribute (`position`, `mask`, `permutation`).
fn ints(frame: &VmFrame<'_>, op: OpId, key: &str) -> Result<Vec<usize>, String> {
    let Some(AttrValue::List(items, _)) = frame.attr(op, key) else {
        return Err(format!("no `{key}`"));
    };
    items
        .iter()
        .map(|item| {
            let n = match item {
                AttrValue::Int(id, _) => frame.module.get_int(*id),
                AttrValue::Typed { value, .. } => match frame.ctx.get_attr(*value) {
                    Some(AttrValue::Int(id, _)) => frame.module.get_int(*id),
                    _ => None,
                },
                _ => None,
            };
            usize::try_from(
                n.ok_or_else(|| format!("`{key}` holds something that is not an integer"))?,
            )
            .map_err(|_| format!("`{key}` holds a negative number"))
        })
        .collect()
}

/// The dimensions of a vector type.
fn dims(frame: &VmFrame<'_>, ty: TypeId) -> Result<Vec<usize>, String> {
    match frame.ctx.get_type(ty.base()) {
        Some(Type::Vector { dims, .. }) => dims
            .iter()
            .map(|d| match d {
                VecDim::Fixed(n) => Ok(*n as usize),
                VecDim::Scalable(n) => Ok(*n as usize * crate::vm::memory::vscale()),
                VecDim::Param(_) => Err("a generic vector size".to_owned()),
            })
            .collect(),
        _ => Err("not a vector type".into()),
    }
}

fn vector(value: Value) -> Result<Vec<Value>, String> {
    value.lanes().ok_or_else(|| "not a vector value".to_owned())
}

/// `(start, count)` of the lanes a constant position of `k` leading dimensions selects, in a vector of dimensions `dims`.
fn window(dims: &[usize], position: &[usize]) -> Result<(usize, usize), String> {
    if position.len() > dims.len() {
        return Err("a position with more dimensions than the vector".into());
    }
    let mut start = 0;
    let mut count: usize = dims.iter().product();
    for (p, d) in position.iter().zip(dims) {
        if p >= d {
            return Err("a position out of range".into());
        }
        count /= d;
        start += p * count;
    }
    Ok((start, count))
}

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    let name = frame.op_name();
    if let Some(done) = super::extra::exec(frame, op, name)? {
        return Ok(Some(done));
    }
    let result_ty = frame.result_type(op, 0).ok();
    let make = |frame: &VmFrame<'_>, lanes: Vec<Value>| -> Value {
        match result_ty {
            Some(t) => make_vector(frame.ctx, t, lanes),
            None => Value::Vector(Arc::new(lanes)),
        }
    };
    let value = match name {
        "vector.splat" => {
            let (n, _) = lanes(frame.ctx, frame.result_type(op, 0)?)
                .ok_or("a vector type of a size that is known")?;
            make(frame, vec![frame.operand(op, 0)?; n])
        }
        "vector.broadcast" => {
            let source = frame.operand(op, 0)?;
            let target = dims(frame, frame.result_type(op, 0)?)?;
            let (n, _) = lanes(frame.ctx, frame.result_type(op, 0)?)
                .ok_or("a vector type of a size that is known")?;
            match source.lanes() {
                // a scalar goes to every lane
                None => make(frame, vec![source; n]),
                // a vector: its dimensions line up with the last ones of the result, and a dimension of 1 is stretched
                Some(items) => {
                    let from = dims(frame, frame.operand_type(op, 0)?)?;
                    if from.len() > target.len() {
                        return Err("a broadcast to a vector of lower rank".into());
                    }
                    let lead = target.len() - from.len();
                    if from
                        .iter()
                        .zip(&target[lead..])
                        .any(|(f, t)| f != t && *f != 1)
                    {
                        return Err("the dimensions of the source do not fit the result".into());
                    }
                    let out = (0..n)
                        .map(|flat| {
                            let mut rest = flat;
                            let mut index = vec![0usize; target.len()];
                            for (k, d) in target.iter().enumerate().rev() {
                                index[k] = rest % d;
                                rest /= d;
                            }
                            let at = from.iter().enumerate().fold(0usize, |at, (k, f)| {
                                at * f + if *f == 1 { 0 } else { index[lead + k] }
                            });
                            items[at].clone()
                        })
                        .collect();
                    make(frame, out)
                }
            }
        }
        "vector.extract" => {
            let items = vector(frame.operand(op, 0)?)?;
            let shape = dims(frame, frame.operand_type(op, 0)?)?;
            let (start, count) = window(&shape, &ints(frame, op, "position")?)?;
            let part = items
                .get(start..start + count)
                .ok_or("a position out of range")?;
            // all the dimensions selected: the element; otherwise the vector of the rest
            if ints(frame, op, "position")?.len() == shape.len() {
                part[0].clone()
            } else {
                make(frame, part.to_vec())
            }
        }
        "vector.insert" => {
            let value = frame.operand(op, 0)?;
            let mut items = vector(frame.operand(op, 1)?)?;
            let shape = dims(frame, frame.operand_type(op, 1)?)?;
            let position = ints(frame, op, "position")?;
            let (start, count) = window(&shape, &position)?;
            if position.len() == shape.len() {
                *items.get_mut(start).ok_or("a position out of range")? = value;
            } else {
                let part = vector(value)?;
                if part.len() != count {
                    return Err("the inserted vector does not fill the position".into());
                }
                items[start..start + count].clone_from_slice(&part);
            }
            make(frame, items)
        }
        "vector.extractelement" => {
            let items = vector(frame.operand(op, 0)?)?;
            items
                .get(frame.operand(op, 1)?.int()? as usize)
                .cloned()
                .ok_or("a position out of range")?
        }
        "vector.insertelement" => {
            let value = frame.operand(op, 0)?;
            let mut items = vector(frame.operand(op, 1)?)?;
            *items
                .get_mut(frame.operand(op, 2)?.int()? as usize)
                .ok_or("a position out of range")? = value;
            make(frame, items)
        }
        "vector.shuffle" => {
            let mut both = vector(frame.operand(op, 0)?)?;
            both.extend(vector(frame.operand(op, 1)?)?);
            let picked = ints(frame, op, "mask")?
                .into_iter()
                .map(|i| {
                    both.get(i)
                        .cloned()
                        .ok_or_else(|| "a mask names a lane that is not there".to_owned())
                })
                .collect::<Result<Vec<_>, _>>()?;
            make(frame, picked)
        }
        "vector.swizzle" => {
            let table = vector(frame.operand(op, 0)?)?;
            let indices = vector(frame.operand(op, 1)?)?;
            let ty = frame.operand_type(op, 0)?;
            let elem_bits = match frame.ctx.get_type(ty.base()) {
                Some(Type::Vector { elem, .. }) => match frame.ctx.get_type(elem.base()) {
                    Some(Type::Integer(bits)) => *bits,
                    _ => 64,
                },
                _ => 64,
            };
            let mask: u64 = if elem_bits >= 64 {
                u64::MAX
            } else {
                (1u64 << elem_bits) - 1
            };
            let zero = Value::Int(0);
            let out: Vec<Value> = indices
                .iter()
                .map(|idx| {
                    let k = (idx.int().unwrap_or(-1) as u64) & mask;
                    if (k as usize) < table.len() {
                        table[k as usize].clone()
                    } else {
                        zero.clone()
                    }
                })
                .collect();
            make(frame, out)
        }
        // the lanes are flat: a new shape is the same lanes
        "vector.shape_cast" => make(frame, vector(frame.operand(op, 0)?)?),
        "vector.transpose" => {
            let items = vector(frame.operand(op, 0)?)?;
            let shape = dims(frame, frame.operand_type(op, 0)?)?;
            let permutation = ints(frame, op, "permutation")?;
            if permutation.len() != shape.len() || {
                let mut seen = permutation.clone();
                seen.sort_unstable();
                seen != (0..shape.len()).collect::<Vec<_>>()
            } {
                return Err("a permutation of the dimensions of the vector".into());
            }
            // result dimension k is source dimension permutation[k]
            let result_shape: Vec<usize> = permutation.iter().map(|p| shape[*p]).collect();
            let total: usize = result_shape.iter().product();
            let mut source_strides = vec![1usize; shape.len()];
            for k in (0..shape.len().saturating_sub(1)).rev() {
                source_strides[k] = source_strides[k + 1] * shape[k + 1];
            }
            let out = (0..total)
                .map(|flat| {
                    let mut rest = flat;
                    let mut at = 0usize;
                    for (k, d) in result_shape.iter().enumerate().rev() {
                        at += (rest % d) * source_strides[permutation[k]];
                        rest /= d;
                    }
                    items[at].clone()
                })
                .collect();
            make(frame, out)
        }
        "vector.reduction" => {
            let element = {
                let t = frame.operand_type(op, 0)?;
                lanes(frame.ctx, t)
                    .map(|(_, e)| e)
                    .ok_or("a reduction of a vector")?
            };
            let kind = frame
                .attr_name(op, "kind")
                .ok_or("a reduction with no kind")?;
            let arith = combine_op(&kind, float_kind(frame.ctx, element).is_some())?;
            // a register of a shape that has one: folded without boxing the lanes (not with an accumulator, which starts the fold)
            if frame.module.op(op).operands.len() == 1 {
                let source = frame.operand(op, 0)?;
                let register = match &source {
                    Value::Simd(s) => Some(**s),
                    Value::Vector(items) => simd::shape(frame.ctx, frame.operand_type(op, 0)?)
                        .and_then(|(e, _)| Simd::pack(e, items)),
                    _ => None,
                };
                if let Some(folded) = register.and_then(|r| r.reduce(&kind)) {
                    frame.set(op, 0, folded)?;
                    return Ok(Some(Flow::Next));
                }
            }
            let items = vector(frame.operand(op, 0)?)?;
            // an accumulator operand starts the fold; otherwise the first lane does
            let mut folded = if frame.module.op(op).operands.len() > 1 {
                Some(frame.operand(op, 1)?)
            } else {
                None
            };
            for item in items {
                folded = Some(match folded {
                    None => item,
                    Some(acc) => apply(frame, op, arith, element, vec![acc, item])?,
                });
            }
            folded.ok_or("a reduction of a vector with no lanes")?
        }
        "vector.bitcast" => {
            // the same bytes read as another element type: through memory, by the layout of both types
            let (from, to) = (frame.operand_type(op, 0)?, frame.result_type(op, 0)?);
            let size = crate::vm::memory::size_of(frame.module, frame.ctx, from)?;
            if size != crate::vm::memory::size_of(frame.module, frame.ctx, to)? {
                return Err("a bitcast between vectors of different sizes".into());
            }
            let mut bytes = vec![0u8; size.max(1)];
            let at = bytes.as_mut_ptr() as usize;
            // SAFETY: `bytes` has the size of both types
            unsafe {
                crate::vm::memory::store(
                    frame.module,
                    frame.ctx,
                    at,
                    from,
                    &frame.operand(op, 0)?,
                )?;
                crate::vm::memory::load(frame.module, frame.ctx, at, to)?
            }
        }
        "vector.load" => {
            let (address, _) = element_address(frame, op, 1, 0)?;
            let ty = frame.result_type(op, 0)?;
            // SAFETY: the program's memref; a bad one is the program's bug
            unsafe { crate::vm::memory::load(frame.module, frame.ctx, address, ty)? }
        }
        "vector.store" => {
            let (address, _) = element_address(frame, op, 2, 1)?;
            let ty = frame.operand_type(op, 0)?;
            let value = frame.operand(op, 0)?;
            // SAFETY: as above
            unsafe { crate::vm::memory::store(frame.module, frame.ctx, address, ty, &value)? };
            return Ok(Some(Flow::Next));
        }
        "vector.create_mask" => {
            let shape = dims(frame, frame.result_type(op, 0)?)?;
            let bounds = frame
                .operands(op)?
                .iter()
                .map(|v| v.int().map(|n| n.max(0) as usize))
                .collect::<Result<Vec<_>, _>>()?;
            if bounds.len() != shape.len() {
                return Err("a mask needs one bound per dimension".into());
            }
            let total: usize = shape.iter().product();
            let lanes_out = (0..total)
                .map(|flat| {
                    let mut rest = flat;
                    let mut inside = true;
                    for (d, bound) in shape.iter().zip(&bounds).rev() {
                        inside &= rest % d < *bound;
                        rest /= d;
                    }
                    Value::Int(inside as i64)
                })
                .collect();
            make(frame, lanes_out)
        }
        "vector.outerproduct" => {
            let (a, b) = (
                vector(frame.operand(op, 0)?)?,
                vector(frame.operand(op, 1)?)?,
            );
            let element = {
                let t = frame.operand_type(op, 0)?;
                lanes(frame.ctx, t)
                    .map(|(_, e)| e)
                    .ok_or("an outer product of vectors")?
            };
            let float = float_kind(frame.ctx, element).is_some();
            let (multiply, add) = if float {
                ("arith.mulf", "arith.addf")
            } else {
                ("arith.muli", "arith.addi")
            };
            let accumulator = if frame.module.op(op).operands.len() > 2 {
                Some(vector(frame.operand(op, 2)?)?)
            } else {
                None
            };
            let mut out = Vec::with_capacity(a.len() * b.len());
            for (i, x) in a.iter().enumerate() {
                for (j, y) in b.iter().enumerate() {
                    let product = apply(frame, op, multiply, element, vec![x.clone(), y.clone()])?;
                    out.push(match &accumulator {
                        Some(acc) => apply(
                            frame,
                            op,
                            add,
                            element,
                            vec![acc[i * b.len() + j].clone(), product],
                        )?,
                        None => product,
                    });
                }
            }
            make(frame, out)
        }
        "vector.print" => {
            // as MLIR's runtime prints it: scalars as they are, a vector as `( a, b )`, one nesting level a dimension; a float as its own type
            let ty = frame.operand_type(op, 0)?;
            let element = lanes(frame.ctx, ty).map_or(ty, |(_, e)| e);
            let kind = float_kind(frame.ctx, element);
            // integers print as signed numbers of their width, as the runtime sign extends them
            let bits = frame.int_bits(element).ok();
            let rendered = match frame.operand(op, 0)?.lanes() {
                Some(items) => render(&items, &dims(frame, ty)?, Shown { kind, bits }),
                None => show(&frame.operand(op, 0)?, Shown { kind, bits }),
            };
            println!("{rendered}");
            return Ok(Some(Flow::Next));
        }
        "vector.transfer_read" => {
            let vector_ty = frame.result_type(op, 0)?;
            let shape = dims(frame, vector_ty)?;
            let (_, element) = lanes(frame.ctx, vector_ty).ok_or("a vector type")?;
            let padding = frame.operand(op, frame.module.op(op).operands.len() - 1)?;
            let access = Transfer::new(frame, op, 0, &shape, element)?;
            let mut out = Vec::with_capacity(access.count);
            for flat in 0..access.count {
                out.push(match access.address(flat)? {
                    // SAFETY: inside the memref's bounds, in the program's memory
                    Some(at) => unsafe {
                        crate::vm::memory::load(frame.module, frame.ctx, at, element)?
                    },
                    None => padding.clone(),
                });
            }
            make(frame, out)
        }
        "vector.transfer_write" => {
            let vector_ty = frame.operand_type(op, 0)?;
            let shape = dims(frame, vector_ty)?;
            let (_, element) = lanes(frame.ctx, vector_ty).ok_or("a vector type")?;
            let items = vector(frame.operand(op, 0)?)?;
            let access = Transfer::new(frame, op, 1, &shape, element)?;
            for (flat, item) in items.iter().enumerate().take(access.count) {
                if let Some(at) = access.address(flat)? {
                    // SAFETY: inside the memref's bounds, in the program's memory
                    unsafe {
                        crate::vm::memory::store(frame.module, frame.ctx, at, element, item)?
                    };
                }
            }
            return Ok(Some(Flow::Next));
        }
        "vector.contract" => contract(frame, op)?,
        "vector.fma" => {
            let kind = {
                let t = frame.result_type(op, 0)?;
                let element = lanes(frame.ctx, t).map_or(t, |(_, e)| e);
                float_kind(frame.ctx, element).ok_or("fma takes floats")?
            };
            let p = crate::vm::num::precision(kind)?;
            let (a, b, c) = (
                vector(frame.operand(op, 0)?)?,
                vector(frame.operand(op, 1)?)?,
                vector(frame.operand(op, 2)?)?,
            );
            // one rounding, at the precision of the type
            let fused = a
                .iter()
                .zip(&b)
                .zip(&c)
                .map(|((x, y), z)| {
                    let (x, y, z) = (
                        crate::vm::num::to_big(x, kind)?,
                        crate::vm::num::to_big(y, kind)?,
                        crate::vm::num::to_big(z, kind)?,
                    );
                    crate::vm::num::float_value(kind, rug::Float::with_val(p, x.mul_add(&y, &z)))
                })
                .collect::<Result<Vec<_>, String>>()?;
            make(frame, fused)
        }
        _ => return Ok(None),
    };
    frame.set(op, 0, value)?;
    Ok(Some(Flow::Next))
}

/// How the elements of a printed vector are shown: floats as their own type, integers as signed numbers of their width.
#[derive(Clone, Copy)]
struct Shown {
    kind: Option<crate::parser::ir::types::FloatKind>,
    bits: Option<u32>,
}

fn show(value: &Value, how: Shown) -> String {
    use crate::parser::ir::types::FloatKind;
    match (value, how.kind) {
        (Value::Int(n), _) => match how.bits {
            Some(bits) if bits == 1 => n.to_string(),
            Some(bits) => crate::vm::num::sext(*n, bits).to_string(),
            None => n.to_string(),
        },
        // an `f32` (and the halves, which print as one) is printed as an `f32`, as the runtime's `printF32` does
        (Value::Float(f), Some(FloatKind::F32 | FloatKind::F16 | FloatKind::BF16)) => {
            (*f as f32).to_string()
        }
        (Value::Float(f), _) => f.to_string(),
        (Value::Wide(_), _) => match how.bits {
            Some(bits) => crate::vm::num::signed(value, bits)
                .map(|n| n.to_string())
                .unwrap_or_default(),
            None => String::new(),
        },
        (Value::BigFloat(f), _) => f.to_string(),
        (other, _) => format!("{other:?}"),
    }
}

/// `( a, b )` for one dimension, nested for more.
fn render(items: &[Value], shape: &[usize], how: Shown) -> String {
    if shape.len() <= 1 {
        return format!(
            "( {} )",
            items
                .iter()
                .map(|v| show(v, how))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let chunk = items.len() / shape[0].max(1);
    format!(
        "( {} )",
        (0..shape[0])
            .map(|i| render(&items[i * chunk..(i + 1) * chunk], &shape[1..], how))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// The address `vector.load`/`store` use: the memref operand at `base` is its descriptor (`alloc`, `aligned`, `offset`, sizes, strides), and the
/// operands from `first` on are the indices; the address is the aligned pointer plus `offset + sum(index * stride)` elements. Also the number of indices.
fn element_address(
    frame: &VmFrame<'_>,
    op: OpId,
    _operands: usize,
    base: usize,
) -> Result<(usize, usize), String> {
    let Value::Struct(descriptor) = frame.operand(op, base)? else {
        return Err("the memory of a vector load or store is a memref descriptor".into());
    };
    let words = crate::vm::boxed::descriptor_words(&descriptor)?;
    let rank = (words.len().saturating_sub(3)) / 2;
    let word = |i: usize| {
        words
            .get(i)
            .copied()
            .ok_or_else(|| "a short descriptor".to_owned())
    };
    let (aligned, offset) = (word(1)?, word(2)?);
    let first = base + 1;
    let indices = frame.module.op(op).operands.len() - first;
    if indices != rank {
        return Err(format!("{indices} indices for a memref of rank {rank}"));
    }
    let mut element = offset;
    for k in 0..rank {
        element += frame.operand(op, first + k)?.int()? * word(3 + rank + k)?;
    }
    // the element type of the memref is the lane type of the vector: the size of one lane
    let vector_ty = if frame.op_name() == "vector.load" {
        frame.result_type(op, 0)?
    } else {
        frame.operand_type(op, 0)?
    };
    let (_, lane) = lanes(frame.ctx, vector_ty).ok_or("a vector type")?;
    let step = crate::vm::memory::size_of(frame.module, frame.ctx, lane)? as i64;
    Ok(((aligned + element * step) as usize, indices))
}

/// A `transfer_read`/`transfer_write` access: the vector's lanes laid on the last dimensions of the memref (the identity map), starting at the
/// indices. A lane outside the memref is not read (the padding stands for it) and not written.
pub(super) struct Transfer {
    aligned: i64,
    offset: i64,
    sizes: Vec<i64>,
    strides: Vec<i64>,
    start: Vec<i64>,
    shape: Vec<usize>,
    /// For each dimension of the vector, the dimension of the memref it moves along (none: a broadcast dimension, which reads one element).
    mapping: Vec<Option<usize>>,
    pub(super) count: usize,
    step: i64,
}

impl Transfer {
    pub(super) fn new(
        frame: &VmFrame<'_>,
        op: OpId,
        base: usize,
        shape: &[usize],
        element: TypeId,
    ) -> Result<Transfer, String> {
        let Value::Struct(descriptor) = frame.operand(op, base)? else {
            return Err("the memory of a transfer is a memref descriptor".into());
        };
        let words = crate::vm::boxed::descriptor_words(&descriptor)?;
        let rank = words.len().saturating_sub(3) / 2;
        let word = |i: usize| -> Result<i64, String> {
            words
                .get(i)
                .copied()
                .ok_or_else(|| "a short descriptor".to_owned())
        };
        let first = base + 1;
        let given = frame.module.op(op).operands.len();
        let wanted = first + rank;
        if given < wanted || shape.len() > rank {
            return Err("a transfer with the wrong number of indices".into());
        }
        let start = (0..rank)
            .map(|k| frame.operand(op, first + k)?.int())
            .collect::<Result<Vec<_>, _>>()?;
        let mapping = transfer_mapping(frame, op, rank, shape.len())?;
        Ok(Transfer {
            aligned: word(1)?,
            offset: word(2)?,
            sizes: (0..rank).map(|k| word(3 + k)).collect::<Result<_, _>>()?,
            strides: (0..rank)
                .map(|k| word(3 + rank + k))
                .collect::<Result<_, _>>()?,
            start,
            shape: shape.to_vec(),
            mapping,
            count: shape.iter().product(),
            step: crate::vm::memory::size_of(frame.module, frame.ctx, element)? as i64,
        })
    }

    /// The address of lane `flat`, or none when it falls outside the memref.
    pub(super) fn address(&self, flat: usize) -> Result<Option<usize>, String> {
        let mut index = self.start.clone();
        let mut rest = flat;
        for (k, d) in self.shape.iter().enumerate().rev() {
            if let Some(p) = self.mapping[k] {
                index[p] += (rest % d) as i64;
            }
            rest /= d;
        }
        if index
            .iter()
            .zip(&self.sizes)
            .any(|(i, size)| *i < 0 || i >= size)
        {
            return Ok(None);
        }
        let element: i64 = self.offset
            + index
                .iter()
                .zip(&self.strides)
                .map(|(i, s)| i * s)
                .sum::<i64>();
        Ok(Some((self.aligned + element * self.step) as usize))
    }
}

/// The affine maps of an attribute list (`indexing_maps`) as their result expressions, and how many dimensions the maps have.
fn affine_maps(
    ctx: &crate::parser::ir::context::Context,
    module: &crate::parser::ir::module::Module,
    op: OpId,
    key: &str,
) -> Result<
    (
        Vec<Vec<crate::parser::dialects::affine::AffineExprId>>,
        usize,
    ),
    String,
> {
    use crate::parser::dialects::affine::{AffineMapId, AffineStore, MAP_KIND};
    let Some(AttrValue::List(items, _)) = attr_of(ctx, module, op, key) else {
        return Err(format!("no `{key}`"));
    };
    let store = ctx.extension::<AffineStore>();
    let mut maps = Vec::new();
    let mut dimensions = 0usize;
    for item in items {
        let AttrValue::Dialect { payload, .. } = item else {
            return Err(format!("`{key}` holds something that is not an affine map"));
        };
        let (kind, id) = payload.to_u32s();
        if kind != MAP_KIND {
            return Err(format!("`{key}` holds something that is not an affine map"));
        }
        let map = store.map(AffineMapId::new(id as i32)).clone();
        dimensions = dimensions.max(map.dims as usize);
        maps.push(map.results.iter().copied().collect());
    }
    Ok((maps, dimensions))
}

/// The value of an affine expression at an iteration point.
fn evaluate(
    ctx: &crate::parser::ir::context::Context,
    expr: crate::parser::dialects::affine::AffineExprId,
    point: &[i64],
) -> Result<i64, String> {
    use crate::parser::dialects::affine::{AffineBinOp, AffineExpr, AffineStore};
    let store = ctx.extension::<AffineStore>();
    fn go(
        store: &AffineStore,
        e: crate::parser::dialects::affine::AffineExprId,
        point: &[i64],
    ) -> Result<i64, String> {
        Ok(match store.expr(e) {
            AffineExpr::Const(c) => *c,
            AffineExpr::Dim(d) => *point
                .get(*d as usize)
                .ok_or("a dimension the point does not have")?,
            AffineExpr::Symbol(_) => return Err("a symbol in an indexing map".into()),
            AffineExpr::Binary { op, lhs, rhs } => {
                let (l, r) = (go(store, *lhs, point)?, go(store, *rhs, point)?);
                match op {
                    AffineBinOp::Add => l.wrapping_add(r),
                    AffineBinOp::Mul => l.wrapping_mul(r),
                    AffineBinOp::Mod if r > 0 => l.rem_euclid(r),
                    AffineBinOp::FloorDiv if r > 0 => l.div_euclid(r),
                    AffineBinOp::CeilDiv if r > 0 => -((-l).div_euclid(r)),
                    _ => return Err("a division by something that is not positive".into()),
                }
            }
        })
    }
    go(&store, expr, point)
}

/// The arithmetic op a vector reduction (or contraction) kind combines with.
pub(crate) fn combine_op(kind: &str, float: bool) -> Result<&'static str, String> {
    Ok(match (kind, float) {
        ("add", false) => "arith.addi",
        ("add", true) => "arith.addf",
        ("mul", false) => "arith.muli",
        ("mul", true) => "arith.mulf",
        ("and", _) => "arith.andi",
        ("or", _) => "arith.ori",
        ("xor", _) => "arith.xori",
        ("minsi", _) => "arith.minsi",
        ("maxsi", _) => "arith.maxsi",
        ("minui", _) => "arith.minui",
        ("maxui", _) => "arith.maxui",
        ("minnumf", _) => "arith.minnumf",
        ("maxnumf", _) => "arith.maxnumf",
        ("minimumf", _) => "arith.minimumf",
        ("maximumf", _) => "arith.maximumf",
        (other, _) => return Err(format!("the kind `{other}`")),
    })
}

/// For each dimension of the transferred vector, the dimension of the memref it moves along: from the `permutation_map` (a transpose names the
/// dimensions in another order, a constant 0 is a broadcast), or the last dimensions in order when there is none.
fn transfer_mapping(
    frame: &VmFrame<'_>,
    op: OpId,
    rank: usize,
    vector_rank: usize,
) -> Result<Vec<Option<usize>>, String> {
    use crate::parser::dialects::affine::{AffineExpr, AffineMapId, AffineStore, MAP_KIND};
    let Some(AttrValue::Dialect { payload, .. }) = frame.attr(op, "permutation_map") else {
        return Ok((0..vector_rank)
            .map(|k| Some(rank - vector_rank + k))
            .collect());
    };
    let (kind, id) = payload.to_u32s();
    if kind != MAP_KIND {
        return Err("a permutation map that is not an affine map".into());
    }
    let store = frame.ctx.extension::<AffineStore>();
    let map = store.map(AffineMapId::new(id as i32)).clone();
    if map.results.len() != vector_rank {
        return Err("a permutation map with as many results as the vector has dimensions".into());
    }
    map.results
        .iter()
        .map(|e| match store.expr(*e) {
            AffineExpr::Dim(d) if (*d as usize) < rank => Ok(Some(*d as usize)),
            AffineExpr::Const(0) => Ok(None),
            _ => Err("a permutation map entry that is neither a dimension nor 0".to_owned()),
        })
        .collect()
}

pub(crate) fn attr_of<'a>(
    ctx: &'a crate::parser::ir::context::Context,
    module: &crate::parser::ir::module::Module,
    op: OpId,
    key: &str,
) -> Option<&'a AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v)),
        _ => None,
    }
}

/// The static iteration space of a `vector.contract`: for every point, the flat index of the element it reads of each operand and of the accumulator.
pub(crate) struct ContractPlan {
    pub points: Vec<[usize; 3]>,
    /// The `kind` (a name), `add` when the op does not say.
    pub kind: String,
}

pub(crate) fn contract_plan(
    ctx: &crate::parser::ir::context::Context,
    module: &crate::parser::ir::module::Module,
    op: OpId,
    types: [TypeId; 3],
) -> Result<ContractPlan, String> {
    use crate::parser::dialects::affine::{AffineExpr, AffineStore};
    let (maps, dimensions) = affine_maps(ctx, module, op, "indexing_maps")?;
    let [map_a, map_b, map_c] = maps.as_slice() else {
        return Err("a contraction has three indexing maps".into());
    };
    let shapes = types
        .iter()
        .map(|t| match ctx.get_type(t.base()) {
            Some(Type::Vector { dims, .. }) => dims
                .iter()
                .map(|d| match d {
                    VecDim::Fixed(n) => Ok(*n as usize),
                    VecDim::Scalable(n) => Ok(*n as usize * crate::vm::memory::vscale()),
                    VecDim::Param(_) => Err("a generic vector size".to_owned()),
                })
                .collect::<Result<Vec<_>, _>>(),
            _ => Err("not a vector type".to_owned()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut extent: Vec<Option<usize>> = vec![None; dimensions];
    {
        let store = ctx.extension::<AffineStore>();
        for (map, shape) in [map_a, map_b, map_c].into_iter().zip(&shapes) {
            if map.len() != shape.len() {
                return Err(
                    "an indexing map with as many results as the operand has dimensions".into(),
                );
            }
            for (e, n) in map.iter().zip(shape) {
                if let AffineExpr::Dim(d) = store.expr(*e) {
                    match extent[*d as usize] {
                        Some(known) if known != *n => {
                            return Err("the operands disagree on the extent of a dimension".into());
                        }
                        _ => extent[*d as usize] = Some(*n),
                    }
                }
            }
        }
    }
    let extent: Vec<usize> = extent
        .into_iter()
        .map(|e| e.ok_or_else(|| "a dimension that no operand is indexed by alone".to_owned()))
        .collect::<Result<_, _>>()?;
    let flat = |map: &[crate::parser::dialects::affine::AffineExprId],
                shape: &[usize],
                point: &[i64]|
     -> Result<usize, String> {
        let mut at = 0usize;
        for (e, n) in map.iter().zip(shape) {
            let v = evaluate(ctx, *e, point)?;
            if v < 0 || v as usize >= *n {
                return Err("an indexing map reads outside its operand".into());
            }
            at = at * n + v as usize;
        }
        Ok(at)
    };
    let total: usize = extent.iter().product();
    let mut point = vec![0i64; dimensions];
    let mut points = Vec::with_capacity(total);
    for n in 0..total {
        let mut rest = n;
        for d in (0..dimensions).rev() {
            point[d] = (rest % extent[d]) as i64;
            rest /= extent[d];
        }
        points.push([
            flat(map_a, &shapes[0], &point)?,
            flat(map_b, &shapes[1], &point)?,
            flat(map_c, &shapes[2], &point)?,
        ]);
    }
    let kind = match attr_of(ctx, module, op, "kind") {
        Some(AttrValue::Id(id, _)) => module.get_ident(*id).to_owned(),
        Some(AttrValue::Str(id, _)) => module.get_string(*id).to_owned(),
        _ => "add".to_owned(),
    };
    Ok(ContractPlan { points, kind })
}

/// `vector.contract`: for every point of the iteration space, `acc[c] = combine(acc[c], a[a] * b[b])` (`combine` is `add` unless the `kind`
/// attribute says another), where the indexing maps (any affine expressions of the iteration dimensions) say which element of each operand the point
/// reads. The extent of a dimension comes from the operand results that are that dimension alone. The accumulator starts as the third operand.
fn contract(frame: &VmFrame<'_>, op: OpId) -> Result<Value, String> {
    let types = [
        frame.operand_type(op, 0)?,
        frame.operand_type(op, 1)?,
        frame.operand_type(op, 2)?,
    ];
    let plan = contract_plan(frame.ctx, frame.module, op, types)?;
    let element = lanes(frame.ctx, types[2])
        .map(|(_, e)| e)
        .ok_or("a vector accumulator")?;
    let float = float_kind(frame.ctx, element).is_some();
    let multiply = if float { "arith.mulf" } else { "arith.muli" };
    let combine = combine_op(&plan.kind, float)?;
    let (a, b) = (
        vector(frame.operand(op, 0)?)?,
        vector(frame.operand(op, 1)?)?,
    );
    let mut acc = vector(frame.operand(op, 2)?)?;
    for [ia, ib, ic] in plan.points {
        let product = apply(
            frame,
            op,
            multiply,
            element,
            vec![a[ia].clone(), b[ib].clone()],
        )?;
        acc[ic] = apply(frame, op, combine, element, vec![acc[ic].clone(), product])?;
    }
    Ok(make_vector(frame.ctx, frame.result_type(op, 0)?, acc))
}
