use crate::parser::{
    ir::{attr::AttrValue, dialect::dialect::Identity, ids::OpId, types::Type},
    rewrite::Matchers,
};

/// What `op` is, when its operands say so.
///
/// * One of them: `select` of a constant condition, `x + 0`, `0 + x`, `x - 0`, `x | 0`, `x ^ 0`, `x << 0`, `x * 1`, `x / 1`, `x & x`, `x | x`,
///   `select %c, %x, %x`, and `select %c, true, false` (`%c`).
/// * A constant: `x - x`, `x ^ x`, `x * 0`, `x & 0`, `x % 1`, and a comparison of a value with itself.
///
/// The rest comes from the rows of `algebra::TABLE`. Integers and `index` only: floats keep their `-0` and NaN.
pub(super) fn identity(m: &Matchers<'_>, op: OpId) -> Option<Identity> {
    let name = m.name(op);
    let results = m.results(op);
    let [result] = results[..] else { return None };
    let ty = m.module().value(result).ty;
    if name == "arith.select" {
        let [c, a, b] = m.operands::<3>(op)?;
        match m.const_int(c) {
            Some(1) => return Some(Identity::Operand(a)),
            Some(0) => return Some(Identity::Operand(b)),
            _ => {}
        }
        if a == b {
            return Some(Identity::Operand(a));
        }
        return (m.const_int(a) == Some(1)
            && m.const_int(b) == Some(0)
            && m.module().value(c).ty == ty)
            .then_some(Identity::Operand(c));
    }
    if name == "arith.cmpi" {
        let [a, b] = m.operands::<2>(op)?;
        if a != b {
            return None;
        }
        let Some(AttrValue::Str(p, _)) = m.attr(op, "predicate") else {
            return None;
        };
        return match m.module().get_string(*p) {
            "eq" | "sle" | "sge" | "ule" | "uge" => Some(Identity::Int(1)),
            "ne" | "slt" | "sgt" | "ult" | "ugt" => Some(Identity::Int(0)),
            _ => None,
        };
    }
    if !matches!(m.ctx.get_type(ty.base())?, Type::Integer(_) | Type::Index) {
        return None;
    }
    let [a, b] = m.operands::<2>(op)?;
    if m.module().value(a).ty != ty || m.module().value(b).ty != ty {
        return None;
    }
    super::algebra::identity(m, name, a, b, ty)
}
