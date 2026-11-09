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
/// Integers and `index` only: floats keep their `-0` and NaN.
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
    if !matches!(
        m.ctx.get_type(ty.base())?,
        Type::Integer(_) | Type::Signed(_) | Type::Unsigned(_) | Type::Index
    ) {
        return None;
    }
    let [a, b] = m.operands::<2>(op)?;
    if m.module().value(a).ty != ty || m.module().value(b).ty != ty {
        return None;
    }
    let (ca, cb) = (m.const_int(a), m.const_int(b));
    let value = Identity::Operand;
    match name {
        "arith.addi" => match (ca, cb) {
            (_, Some(0)) => Some(value(a)),
            (Some(0), _) => Some(value(b)),
            _ => None,
        },
        "arith.ori" => match (ca, cb) {
            (_, Some(0)) => Some(value(a)),
            (Some(0), _) => Some(value(b)),
            _ if a == b => Some(value(a)),
            _ => None,
        },
        "arith.xori" => match (ca, cb) {
            (_, Some(0)) => Some(value(a)),
            (Some(0), _) => Some(value(b)),
            _ if a == b => Some(Identity::Int(0)),
            _ => None,
        },
        "arith.subi" => match cb {
            Some(0) => Some(value(a)),
            _ if a == b => Some(Identity::Int(0)),
            _ => None,
        },
        "arith.shli" | "arith.shrsi" | "arith.shrui" => (cb == Some(0)).then_some(value(a)),
        "arith.muli" => match (ca, cb) {
            (_, Some(1)) => Some(value(a)),
            (Some(1), _) => Some(value(b)),
            (_, Some(0)) | (Some(0), _) => Some(Identity::Int(0)),
            _ => None,
        },
        "arith.divsi" | "arith.divui" => (cb == Some(1)).then_some(value(a)),
        "arith.remsi" | "arith.remui" => (cb == Some(1)).then_some(Identity::Int(0)),
        "arith.andi" => match (ca, cb) {
            (_, Some(0)) | (Some(0), _) => Some(Identity::Int(0)),
            _ if a == b => Some(value(a)),
            _ => None,
        },
        _ => None,
    }
}
