//! Folds that read through the lanes of a vector: a lane of a `splat`, of a `broadcast` of a scalar, or of an
//! `insertelement` is the value that was put there.
//!
//! ```text
//! %v = vector.splat %x : vector<4xf32>
//! %y = vector.extractelement %v[%i] : vector<4xf32>          →  %y is %x
//! %w = vector.insertelement %x, %d[%i] : vector<4xf32>
//! %z = vector.extractelement %w[%i] : vector<4xf32>          →  %z is %x
//! %z = vector.extractelement %w[%j] : vector<4xf32>          →  extractelement %d[%j]   (both indices constant, unequal)
//! %w = vector.insertelement %x, %s[%i]   with %s = splat %x  →  %s
//! ```

use crate::parser::rewrite::{Matchers, PatternSet};

pub fn register(set: &mut PatternSet) {
    patterns(set);
}

/// The scalar a vector is made of lane for lane, and the position of the lane that differs when one does.
fn lane(
    m: &Matchers<'_>,
    vector: crate::parser::ir::ids::ValueId,
    position: crate::parser::ir::ids::ValueId,
) -> Option<Lane> {
    let def = m.defining_op(vector)?;
    match m.name(def) {
        "vector.splat" => Some(Lane::Value(m.operand(def, 0)?)),
        "vector.broadcast" => {
            let source = m.operand(def, 0)?;
            // only a scalar is the same in every lane
            let result = m.module().value(m.results(def).first().copied()?).ty;
            match m.ctx.get_type(result.base())? {
                crate::parser::ir::types::Type::Vector { elem, .. }
                    if *elem == m.module().value(source).ty =>
                {
                    Some(Lane::Value(source))
                }
                _ => None,
            }
        }
        "vector.insertelement" => {
            let [x, dest, at] = m.operands::<3>(def)?;
            if at == position
                || matches!((m.const_i128(at), m.const_i128(position)), (Some(a), Some(b)) if a == b)
            {
                Some(Lane::Value(x))
            } else if matches!((m.const_i128(at), m.const_i128(position)), (Some(a), Some(b)) if a != b)
            {
                Some(Lane::Behind(dest))
            } else {
                None
            }
        }
        _ => None,
    }
}

enum Lane {
    /// The lane is this value.
    Value(crate::parser::ir::ids::ValueId),
    /// The lane is the same one of this earlier vector.
    Behind(crate::parser::ir::ids::ValueId),
}

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("vector.extractelement")
        .named("vector-extract-through")
        .run(|rw, op| {
            let [vector, position] = rw.m().operands::<2>(op)?;
            match lane(&rw.m(), vector, position)? {
                Lane::Value(x) => rw.replace(op, &[x]),
                Lane::Behind(earlier) => rw.modify(op, |m| m.set_operand(0, earlier)),
            }
        });
    set.on("vector.insertelement")
        .named("vector-insert-same")
        .run(|rw, op| {
            let [x, dest, _] = rw.m().operands::<3>(op)?;
            let def = rw.m().defined_by(dest, "vector.splat")?;
            (rw.m().operand(def, 0)? == x).then_some(())?;
            rw.replace(op, &[dest])
        });
}
