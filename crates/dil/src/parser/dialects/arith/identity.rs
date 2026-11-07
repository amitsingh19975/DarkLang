use crate::parser::{
    ir::{
        ids::{OpId, ValueId},
        types::Type,
    },
    rewrite::Matchers,
};

/// The operand `op` is, when an identity says so: `x + 0`, `0 + x`, `x - 0`, `x | 0`, `x ^ 0`, `x << 0`, `x * 1`,
/// `x / 1`, `x & x`, `x | x` and `select %c, %x, %x`. Integers and `index` only: floats keep their `-0` and NaN.
pub(super) fn identity(m: &Matchers<'_>, op: OpId) -> Option<ValueId> {
    let name = m.name(op);
    let results = m.results(op);
    let [result] = results[..] else { return None };
    let ty = m.module().value(result).ty;
    if name == "arith.select" {
        let [_, a, b] = m.operands::<3>(op)?;
        return (a == b).then_some(a);
    }
    if !matches!(m.ctx.get_type(ty.base())?, Type::Integer(_) | Type::Index) {
        return None;
    }
    let [a, b] = m.operands::<2>(op)?;
    if m.module().value(a).ty != ty || m.module().value(b).ty != ty {
        return None;
    }
    let (ca, cb) = (m.const_int(a), m.const_int(b));
    match name {
        "arith.addi" | "arith.ori" | "arith.xori" => match (ca, cb) {
            (_, Some(0)) => Some(a),
            (Some(0), _) => Some(b),
            _ if name == "arith.ori" && a == b => Some(a),
            _ => None,
        },
        "arith.subi" | "arith.shli" | "arith.shrsi" | "arith.shrui" => (cb == Some(0)).then_some(a),
        "arith.muli" => match (ca, cb) {
            (_, Some(1)) => Some(a),
            (Some(1), _) => Some(b),
            _ => None,
        },
        "arith.divsi" | "arith.divui" => (cb == Some(1)).then_some(a),
        "arith.andi" => (a == b).then_some(a),
        _ => None,
    }
}
