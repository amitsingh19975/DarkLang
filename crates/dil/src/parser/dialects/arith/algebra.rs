//! What the integer ops of `arith` are, as data, and the rewrites that data gives for free.
//!
//! Each op has a row in [`TABLE`]: whether it is commutative and associative, which element
//! leaves a value alone (`x + 0`), which one swallows it (`x * 0`), which one makes the result
//! zero (`x % 1`), and what `x op x` is (`x - x` is `0`, `x & x` is `x`). One row replaces the
//! rules that would be written op by op, and a new op gets all of them by adding its row.
//!
//! What the rows drive:
//!
//! * [`identity`]: the op is one of its operands or zero, by the elements above. `gvn` and
//!   `fold-constants` both use it.
//! * [`add_patterns`]: a constant goes to the right of a commutative op (`3 + x` is `x + 3`), a chain
//!   of an associative one folds its constants (`(x + 1) + 2` is `x + 3`), and a subtraction of a
//!   constant is an addition of its negation (`x - 3` is `x + -3`), so a mixed chain folds too.
//!
//! The rows hold for integers of a fixed width (arithmetic wraps) and, for the elements that do
//! not depend on the width, for `index`. Floats have no row: `(a + b) + c` is not `a + (b + c)`
//! for them, and `x * 1` keeps a NaN's payload.

use rug::Integer;

use crate::parser::ir::attr::AttrValue;

use crate::parser::{
    ir::{
        dialect::dialect::Identity,
        ids::{TypeId, ValueId},
        types::Type,
    },
    rewrite::{Matchers, OpSpec, PatternSet},
};

/// A value that is the same in every integer type that has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Elem {
    Zero,
    One,
    /// Every bit set: `-1`.
    AllOnes,
    /// The smallest signed number.
    SignedMin,
    /// The largest signed number.
    SignedMax,
}

/// What `x op x` is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Same {
    /// Nothing is known.
    Unknown,
    /// `x`: the op is idempotent.
    Operand,
    /// `0`: the op is its own inverse (`x - x`, `x ^ x`).
    Zero,
}

/// The algebra of one op.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Algebra {
    pub name: &'static str,
    /// `a op b` is `b op a`. Must be what the dialect says in its flags (a test checks it).
    pub commutative: bool,
    /// `(a op b) op c` is `a op (b op c)`.
    pub associative: bool,
    /// `x op e` is `x` (and `e op x` when the op is commutative).
    pub identity: Option<Elem>,
    /// `x op a` is `a` (and `a op x` when the op is commutative).
    pub absorbing: Option<Elem>,
    /// `x op e` is `0`.
    pub zeroed_by: Option<Elem>,
    pub same: Same,
}

const fn row(name: &'static str) -> Algebra {
    Algebra {
        name,
        commutative: false,
        associative: false,
        identity: None,
        absorbing: None,
        zeroed_by: None,
        same: Same::Unknown,
    }
}

const fn ac(name: &'static str) -> Algebra {
    Algebra {
        commutative: true,
        associative: true,
        ..row(name)
    }
}

pub(crate) const TABLE: &[Algebra] = &[
    Algebra {
        identity: Some(Elem::Zero),
        ..ac("arith.addi")
    },
    Algebra {
        identity: Some(Elem::One),
        absorbing: Some(Elem::Zero),
        ..ac("arith.muli")
    },
    Algebra {
        identity: Some(Elem::AllOnes),
        absorbing: Some(Elem::Zero),
        same: Same::Operand,
        ..ac("arith.andi")
    },
    Algebra {
        identity: Some(Elem::Zero),
        absorbing: Some(Elem::AllOnes),
        same: Same::Operand,
        ..ac("arith.ori")
    },
    Algebra {
        identity: Some(Elem::Zero),
        same: Same::Zero,
        ..ac("arith.xori")
    },
    Algebra {
        identity: Some(Elem::SignedMin),
        absorbing: Some(Elem::SignedMax),
        same: Same::Operand,
        ..ac("arith.maxsi")
    },
    Algebra {
        identity: Some(Elem::Zero),
        absorbing: Some(Elem::AllOnes),
        same: Same::Operand,
        ..ac("arith.maxui")
    },
    Algebra {
        identity: Some(Elem::SignedMax),
        absorbing: Some(Elem::SignedMin),
        same: Same::Operand,
        ..ac("arith.minsi")
    },
    Algebra {
        identity: Some(Elem::AllOnes),
        absorbing: Some(Elem::Zero),
        same: Same::Operand,
        ..ac("arith.minui")
    },
    Algebra {
        identity: Some(Elem::Zero),
        same: Same::Zero,
        ..row("arith.subi")
    },
    Algebra {
        identity: Some(Elem::Zero),
        ..row("arith.shli")
    },
    Algebra {
        identity: Some(Elem::Zero),
        ..row("arith.shrsi")
    },
    Algebra {
        identity: Some(Elem::Zero),
        ..row("arith.shrui")
    },
    Algebra {
        identity: Some(Elem::One),
        ..row("arith.divsi")
    },
    Algebra {
        identity: Some(Elem::One),
        ..row("arith.divui")
    },
    Algebra {
        zeroed_by: Some(Elem::One),
        ..row("arith.remsi")
    },
    Algebra {
        zeroed_by: Some(Elem::One),
        ..row("arith.remui")
    },
];

/// The row of op `name`.
pub(crate) fn of(name: &str) -> Option<&'static Algebra> {
    TABLE.iter().find(|a| a.name == name)
}

/// What a type allows: the width of a fixed-width integer, or `index`, whose width is the target's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Width {
    Fixed(u32),
    Index,
}

fn width_of(m: &Matchers<'_>, ty: TypeId) -> Option<Width> {
    match m.ctx.get_type(ty.base())? {
        Type::Integer(bits) if *bits >= 1 => Some(Width::Fixed(*bits)),
        Type::Index => Some(Width::Index),
        _ => None,
    }
}

/// `x` as an unsigned number of `bits` bits.
fn unsigned(x: &Integer, bits: u32) -> Integer {
    let modulus = Integer::from(1) << bits;
    let r = Integer::from(x % &modulus);
    if r < 0 { r + modulus } else { r }
}

/// Whether the constant `c` is the element `e` of a type of this width. An element that depends
/// on the width is nothing for `index`.
fn is_elem(c: &Integer, e: Elem, width: Width) -> bool {
    match (width, e) {
        (_, Elem::Zero) => *c == 0,
        (_, Elem::One) => *c == 1,
        (Width::Index, _) => false,
        (Width::Fixed(bits), Elem::AllOnes) => {
            unsigned(c, bits) == (Integer::from(1) << bits) - 1
        }
        (Width::Fixed(bits), Elem::SignedMin) => {
            unsigned(c, bits) == Integer::from(1) << (bits - 1)
        }
        (Width::Fixed(bits), Elem::SignedMax) => {
            unsigned(c, bits) == (Integer::from(1) << (bits - 1)) - 1
        }
    }
}

/// What `name a, b` of a type of one of the widths is, by the row of the op: one of the operands, or
/// zero. `None` when the op has no row, an operand is not that element, or the type is not an
/// integer.
pub(crate) fn identity(
    m: &Matchers<'_>,
    name: &str,
    a: ValueId,
    b: ValueId,
    ty: TypeId,
) -> Option<Identity> {
    let alg = of(name)?;
    let width = width_of(m, ty)?;
    let (ca, cb) = (m.const_value(a), m.const_value(b));
    let is = |c: &Option<Integer>, e: Option<Elem>| match (c, e) {
        (Some(c), Some(e)) => is_elem(c, e, width),
        _ => false,
    };
    if is(&cb, alg.identity) {
        return Some(Identity::Operand(a));
    }
    if alg.commutative && is(&ca, alg.identity) {
        return Some(Identity::Operand(b));
    }
    if is(&cb, alg.absorbing) {
        return Some(Identity::Operand(b));
    }
    if alg.commutative && is(&ca, alg.absorbing) {
        return Some(Identity::Operand(a));
    }
    if is(&cb, alg.zeroed_by) || (alg.commutative && is(&ca, alg.zeroed_by)) {
        return Some(Identity::Int(0));
    }
    if a == b {
        return match alg.same {
            Same::Operand => Some(Identity::Operand(a)),
            Same::Zero => Some(Identity::Int(0)),
            Same::Unknown => None,
        };
    }
    None
}

/// The rewrites the rows give. Added to `simplify` and `fold-constants`, which fold the constant
/// the associative rewrite leaves behind.
enum Side {
    Value(crate::parser::ir::ids::ValueId),
    One,
}

/// Whether `v` is the result of `op`.
fn pm_is(m: &Matchers<'_>, v: crate::parser::ir::ids::ValueId, op: crate::parser::ir::ids::OpId) -> bool {
    m.defining_op(v) == Some(op)
}

pub fn add_patterns(set: &mut PatternSet) {
    for alg in TABLE.iter().filter(|a| a.commutative) {
        let name = alg.name;
        // a constant goes to the right: the other rules, and a reader, look for `x op c`
        set.on(name).named("arith-constant-right").run(|rw, op| {
            let m = rw.m();
            let [a, b] = m.operands::<2>(op)?;
            width_of(&m, m.module().value(a).ty)?;
            (m.const_value(a).is_some() && m.const_value(b).is_none()).then_some(())?;
            rw.modify(op, |o| o.set_operands(&[b, a]))
        });
        if alg.associative {
            // `(x op c1) op c2` is `x op (c1 op c2)`
            set.on(name).named("arith-reassociate").run(move |rw, op| {
                let (x, c1, c2, ty) = {
                    let m = rw.m();
                    let [y, c2] = m.operands::<2>(op)?;
                    let ty = m.module().value(m.results(op).first().copied()?).ty;
                    // `index` has no width to wrap in, so what two constants make is not known
                    matches!(width_of(&m, ty)?, Width::Fixed(_)).then_some(())?;
                    m.const_value(c2)?;
                    m.const_value(y).is_none().then_some(())?;
                    let inner = m.defined_by(y, name)?;
                    // an inner op someone else reads stays, and the chain would not be shorter
                    m.has_one_use(y).then_some(())?;
                    let [x, c1] = m.operands::<2>(inner)?;
                    m.const_value(c1)?;
                    (x, c1, c2, ty)
                };
                let folded = rw.create_before(op, OpSpec::new(name).operands(&[c1, c2]).result(ty));
                let folded = rw.results(folded)[0];
                rw.modify(op, |o| o.set_operands(&[x, folded]))
            });
        }
    }
    // floats: `(x op c1) op c2` is `x op (c1 op c2)` only when both ops say `reassoc` (the grouping changes the rounding); the constants then fold
    for name in ["arith.addf", "arith.mulf"] {
        // a constant goes to the right (`a + b` is `b + a` exactly, flags or not)
        set.on(name).named("arith-constant-right-float").run(|rw, op| {
            let m = rw.m();
            let [a, b] = m.operands::<2>(op)?;
            (m.const_real(a).is_some() && m.const_real(b).is_none()).then_some(())?;
            rw.modify(op, |o| o.set_operands(&[b, a]))
        });
        set.on(name).named("arith-reassociate-float").run(move |rw, op| {
            use super::fastmath::FastMath;
            let (x, c1, c2, ty, flag) = {
                let m = rw.m();
                let [y, c2] = m.operands::<2>(op)?;
                let ty = m.module().value(m.results(op).first().copied()?).ty;
                m.const_real(c2)?;
                m.const_real(y).is_none().then_some(())?;
                let inner = m.defined_by(y, name)?;
                m.has_one_use(y).then_some(())?;
                let reassoc = |o| FastMath::of(m.module(), m.attr(o, "fastmath")).has(FastMath::REASSOC);
                (reassoc(op) && reassoc(inner)).then_some(())?;
                let [x, c1] = m.operands::<2>(inner)?;
                m.const_real(c1)?;
                // the flag of the new op: the inner op's own, so it is allowed what the two were
                let key = m.module().attr_key("fastmath");
                let flag = match m.ctx.get_attr(m.module().op(inner).attrs)? {
                    AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)?,
                    _ => return None,
                };
                (x, c1, c2, ty, flag)
            };
            let folded = rw.create_before(op, OpSpec::new(name).operands(&[c1, c2]).result(ty).attr("fastmath", flag));
            let folded = rw.results(folded)[0];
            rw.modify(op, |o| o.set_operands(&[x, folded]))
        });
    }
    // what the flags that say a value is no NaN and no infinity, and that the sign of a zero does not matter, license
    set.on("arith.subf").named("arith-float-self-difference").run(|rw, op| {
        use super::fastmath::FastMath;
        let (attr, ty) = {
            let m = rw.m();
            let [a, b] = m.operands::<2>(op)?;
            (a == b).then_some(())?;
            let f = FastMath::of(m.module(), m.attr(op, "fastmath"));
            (f.has(FastMath::NNAN) && f.has(FastMath::NINF)).then_some(())?;
            let ty = m.module().value(a).ty;
            crate::parser::passes::float_zero(&m, ty)?
        };
        let zero = rw.constant(op, attr, ty);
        rw.replace(op, &[zero])
    });
    set.on("arith.mulf").named("arith-float-times-zero").run(|rw, op| {
        use super::fastmath::FastMath;
        let (attr, ty) = {
            let m = rw.m();
            let [_, z] = m.operands::<2>(op)?;
            m.const_real(z).is_some_and(|r| r.to_string().parse::<f64>().is_ok_and(|v| v == 0.0)).then_some(())?;
            let f = FastMath::of(m.module(), m.attr(op, "fastmath"));
            (f.has(FastMath::NNAN) && f.has(FastMath::NINF) && f.has(FastMath::NSZ)).then_some(())?;
            crate::parser::passes::float_zero(&m, m.module().value(z).ty)?
        };
        let zero = rw.constant(op, attr, ty);
        rw.replace(op, &[zero])
    });
    // with `arcp`, a division by a constant is a product by its reciprocal (`arcp` allows the rounding that changes)
    set.on("arith.divf").named("arith-float-reciprocal").run(|rw, op| {
        use super::fastmath::FastMath;
        let (x, attr, ty, flag) = {
            let m = rw.m();
            let [x, c] = m.operands::<2>(op)?;
            (FastMath::of(m.module(), m.attr(op, "fastmath")).has(FastMath::ARCP)).then_some(())?;
            let (attr, ty) = crate::parser::passes::exact_reciprocal(&m, c)?;
            let key = m.module().attr_key("fastmath");
            let flag = match m.ctx.get_attr(m.module().op(op).attrs)? {
                AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)?,
                _ => return None,
            };
            (x, attr, ty, flag)
        };
        let r = rw.constant(op, attr, ty);
        rw.replace_with(op, OpSpec::new("arith.mulf").operands(&[x, r]).result(ty).attr("fastmath", flag))
    });
    // `contract`: a product and a sum may be one fused op, rounded once. With `reassoc` too they are left apart: the backend
    // fuses them itself, and LLVM splits a sum over lanes made of `fadd`s, not one made of `llvm.fma` calls
    set.on("arith.addf").named("arith-float-contract").run(|rw, op| {
        use super::fastmath::FastMath;
        let (x, y, z, ty, is_vec, flag) = {
            let m = rw.m();
            let contract = |o| FastMath::of(m.module(), m.attr(o, "fastmath")).has(FastMath::CONTRACT);
            contract(op).then_some(())?;
            (!FastMath::of(m.module(), m.attr(op, "fastmath")).has(FastMath::REASSOC)).then_some(())?;
            let [a, b] = m.operands::<2>(op)?;
            let ty = m.module().value(a).ty;
            let (product, other) = [(a, b), (b, a)].into_iter().find(|&(p, _)| {
                m.has_one_use(p) && m.defined_by(p, "arith.mulf").is_some_and(contract)
            })?;
            let [x, y] = m.operands::<2>(m.defined_by(product, "arith.mulf")?)?;
            let is_vec = matches!(m.ctx.get_type(ty.base()), Some(Type::Vector { .. }));
            // the fused op may do only what the sum it replaces was allowed to
            let key = m.module().attr_key("fastmath");
            let flag = match m.ctx.get_attr(m.module().op(op).attrs)? {
                AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)?,
                _ => return None,
            };
            (x, y, other, ty, is_vec, flag)
        };
        let fma_op = if is_vec { "vector.fma" } else { "math.fma" };
        rw.replace_with(op, OpSpec::new(fma_op).operands(&[x, y, z]).result(ty).attr("fastmath", flag))
    });
    // `reassoc`: a constant in the middle of a chain goes to the outside, where the rule above folds it with the next (`(x + c1) + y` is `(x + y) + c1`)
    for name in ["arith.addf", "arith.mulf"] {
        set.on(name).named("arith-float-constant-outward").run(move |rw, op| {
            use super::fastmath::FastMath;
            let (a, c1, b, ty, flag) = {
                let m = rw.m();
                let [y, b] = m.operands::<2>(op)?;
                let ty = m.module().value(b).ty;
                m.const_real(b).is_none().then_some(())?;
                let inner = m.defined_by(y, name)?;
                m.has_one_use(y).then_some(())?;
                let reassoc = |o| FastMath::of(m.module(), m.attr(o, "fastmath")).has(FastMath::REASSOC);
                (reassoc(op) && reassoc(inner)).then_some(())?;
                let [a, c1] = m.operands::<2>(inner)?;
                m.const_real(c1)?;
                m.const_real(a).is_none().then_some(())?;
                let key = m.module().attr_key("fastmath");
                let flag = match m.ctx.get_attr(m.module().op(inner).attrs)? {
                    AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)?,
                    _ => return None,
                };
                (a, c1, b, ty, flag)
            };
            let rest = rw.create_before(op, OpSpec::new(name).operands(&[a, b]).result(ty).attr("fastmath", flag));
            let rest = rw.results(rest)[0];
            rw.modify(op, |o| o.set_operands(&[rest, c1]))
        });
    }
    // `x + x` is `x * 2`, exactly, and then a sum of multiples of one value is one multiple of it
    set.on("arith.addf").named("arith-float-double").run(|rw, op| {
        let (x, attr, ty, flag) = {
            let m = rw.m();
            let [a, b] = m.operands::<2>(op)?;
            (a == b).then_some(())?;
            let ty = m.module().value(a).ty;
            let (attr, ty) = crate::parser::passes::float_value(&m, ty, 2.0)?;
            let key = m.module().attr_key("fastmath");
            let flag = match m.ctx.get_attr(m.module().op(op).attrs) {
                Some(AttrValue::Dict(items, _)) => items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v),
                _ => None,
            };
            (a, attr, ty, flag)
        };
        let two = rw.constant(op, attr, ty);
        let spec = OpSpec::new("arith.mulf").operands(&[x, two]).result(ty);
        rw.replace_with(op, match flag { Some(f) => spec.attr("fastmath", f), None => spec })
    });
    // `reassoc`: `a*c1 + a*c2` is `a*(c1 + c2)`, `a*c + a` is `a*(c + 1)`, and `a*b + a*c` is `a*(b + c)`: one product less
    set.on("arith.addf").named("arith-float-factor").run(|rw, op| {
        use super::fastmath::FastMath;
        let (a, left, right, ty, flag) = {
            let m = rw.m();
            let reassoc = |o| FastMath::of(m.module(), m.attr(o, "fastmath")).has(FastMath::REASSOC);
            reassoc(op).then_some(())?;
            let [p, q] = m.operands::<2>(op)?;
            let ty = m.module().value(p).ty;
            let product = |v| m.defined_by(v, "arith.mulf").filter(|&o| m.has_one_use(v) && reassoc(o));
            let (pm, qm) = (product(p), product(q));
            let key = m.module().attr_key("fastmath");
            let flag = match m.ctx.get_attr(m.module().op(op).attrs)? {
                AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)?,
                _ => return None,
            };
            match (pm, qm) {
                (Some(pm), Some(qm)) => {
                    let [a1, b1] = m.operands::<2>(pm)?;
                    let [a2, b2] = m.operands::<2>(qm)?;
                    // the shared factor, in either place of either product
                    let (a, l, r) = if a1 == a2 { (a1, b1, b2) } else if a1 == b2 { (a1, b1, a2) } else if b1 == a2 { (b1, a1, b2) } else if b1 == b2 { (b1, a1, a2) } else { return None };
                    (a, Side::Value(l), Side::Value(r), ty, flag)
                }
                (Some(pm), None) | (None, Some(pm)) => {
                    let other = if pm_is(&m, p, pm) { q } else { p };
                    let [a1, b1] = m.operands::<2>(pm)?;
                    let c = if a1 == other { b1 } else if b1 == other { a1 } else { return None };
                    (other, Side::Value(c), Side::One, ty, flag)
                }
                (None, None) => return None,
            }
        };
        let one = match (&left, &right) {
            (_, Side::One) => {
                let m = rw.m();
                Some(crate::parser::passes::float_value(&m, ty, 1.0)?)
            }
            _ => None,
        };
        let (Side::Value(l), r) = (left, right) else { return None };
        let r = match r {
            Side::Value(r) => r,
            Side::One => {
                let (attr, ty) = one?;
                rw.constant(op, attr, ty)
            }
        };
        let sum = rw.create_before(op, OpSpec::new("arith.addf").operands(&[l, r]).result(ty).attr("fastmath", flag));
        let sum = rw.results(sum)[0];
        rw.replace_with(op, OpSpec::new("arith.mulf").operands(&[a, sum]).result(ty).attr("fastmath", flag))
    });
    // `afn`: functions may be approximated, so a power by a small constant is the cheaper function, and a reciprocal root is `rsqrt`
    set.on("math.powf").named("arith-afn-power").run(|rw, op| {
        use super::fastmath::FastMath;
        let (x, name, ty) = {
            let m = rw.m();
            let [x, e] = m.operands::<2>(op)?;
            (FastMath::of(m.module(), m.attr(op, "fastmath")).has(FastMath::AFN)).then_some(())?;
            let e = crate::parser::convert::attrs::real_to_f64(m.const_real(e)?);
            let ty = m.module().value(x).ty;
            let name = if e == 0.5 { "math.sqrt" } else if e == -0.5 { "math.rsqrt" } else if e == 2.0 { "arith.mulf" } else { return None };
            (x, name, ty)
        };
        let spec = if name == "arith.mulf" { OpSpec::new(name).operands(&[x, x]) } else { OpSpec::new(name).operands(&[x]) };
        rw.replace_with(op, spec.result(ty))
    });
    set.on("arith.divf").named("arith-afn-reciprocal-root").run(|rw, op| {
        use super::fastmath::FastMath;
        let (x, ty) = {
            let m = rw.m();
            let [one, r] = m.operands::<2>(op)?;
            (FastMath::of(m.module(), m.attr(op, "fastmath")).has(FastMath::AFN)).then_some(())?;
            (crate::parser::convert::attrs::real_to_f64(m.const_real(one)?) == 1.0).then_some(())?;
            m.has_one_use(r).then_some(())?;
            let sqrt = m.defined_by(r, "math.sqrt")?;
            let [x] = m.operands::<1>(sqrt)?;
            (x, m.module().value(x).ty)
        };
        rw.replace_with(op, OpSpec::new("math.rsqrt").operands(&[x]).result(ty))
    });
    // `x - c` is `x + -c`: one form, so a chain of both folds and `gvn` sees one expression
    set.on("arith.subi").named("arith-sub-constant").run(|rw, op| {
        let (x, attr, ty) = {
            let m = rw.m();
            let [x, c] = m.operands::<2>(op)?;
            let ty = m.module().value(c).ty;
            let Width::Fixed(bits) = width_of(&m, ty)? else {
                return None;
            };
            let value = m.const_value(c)?;
            m.const_value(x).is_none().then_some(())?;
            let (attr, ty) = crate::parser::passes::int_constant(&m, ty, bits, &Integer::from(-value));
            (x, attr, ty)
        };
        let negated = rw.constant(op, attr, ty);
        rw.replace_with(op, OpSpec::new("arith.addi").operands(&[x, negated]).result(ty))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::ir::flags::OpFlags;

    /// The rows say what the dialect's flags say.
    #[test]
    fn the_table_agrees_with_the_flags_of_the_ops() {
        use crate::parser::ir::dialect::dialect::IrDialect;
        let dialect = super::super::ArithDialect;
        for alg in TABLE {
            let flags = dialect.op_flags(alg.name);
            assert_eq!(
                flags.contains(OpFlags::COMMUTATIVE),
                alg.commutative,
                "{}",
                alg.name
            );
            assert!(
                !alg.associative || alg.commutative,
                "{}: only a commutative op is folded as a chain",
                alg.name
            );
            assert!(of(alg.name).is_some());
        }
    }


    /// `name a b` on `bits`-bit numbers (as unsigned), with wrapping arithmetic.
    fn eval(name: &str, a: u64, b: u64, bits: u32) -> Option<u64> {
        let mask = (1u64 << bits) - 1;
        let signed = |x: u64| -> i64 {
            if bits > 0 && x >> (bits - 1) & 1 == 1 {
                x as i64 - (1i64 << bits)
            } else {
                x as i64
            }
        };
        let r = match name {
            "arith.addi" => a.wrapping_add(b),
            "arith.subi" => a.wrapping_sub(b),
            "arith.muli" => a.wrapping_mul(b),
            "arith.andi" => a & b,
            "arith.ori" => a | b,
            "arith.xori" => a ^ b,
            "arith.maxsi" => signed(a).max(signed(b)) as u64,
            "arith.minsi" => signed(a).min(signed(b)) as u64,
            "arith.maxui" => a.max(b),
            "arith.minui" => a.min(b),
            // a shift by the width or more is not folded, so only the ones in range matter
            "arith.shli" => (b < bits as u64).then(|| a << b)?,
            "arith.shrui" => (b < bits as u64).then(|| a >> b)?,
            "arith.shrsi" => (b < bits as u64).then(|| (signed(a) >> b) as u64)?,
            "arith.divui" => a.checked_div(b)?,
            "arith.remui" => a.checked_rem(b)?,
            "arith.divsi" => signed(a).checked_div(signed(b))? as u64,
            "arith.remsi" => signed(a).checked_rem(signed(b))? as u64,
            other => panic!("no evaluation for {other}"),
        };
        Some(r & mask)
    }

    /// Every number of `bits` bits that `is_elem` takes for `e`.
    fn elements(e: Elem, bits: u32) -> Vec<u64> {
        (0..1u64 << bits)
            .filter(|&c| is_elem(&Integer::from(c), e, Width::Fixed(bits)))
            .collect()
    }

    /// The rows are true, for every number of a few widths: the elements exist once and do what the
    /// row says, and the properties hold. A wrong row would make the optimizer change a program.
    #[test]
    fn every_row_holds_for_every_number_of_small_widths() {
        for bits in [1u32, 2, 3, 4, 5] {
            let all = 0..1u64 << bits;
            for alg in TABLE {
                let name = alg.name;
                for (what, elem) in [
                    ("identity", alg.identity),
                    ("absorbing", alg.absorbing),
                    ("zeroed_by", alg.zeroed_by),
                ] {
                    let Some(e) = elem else { continue };
                    let found = elements(e, bits);
                    assert_eq!(found.len(), 1, "{name} {what} {e:?} at {bits} bits");
                    let e = found[0];
                    for x in all.clone() {
                        let sides = [eval(name, x, e, bits)]
                            .into_iter()
                            .chain(alg.commutative.then(|| eval(name, e, x, bits)));
                        for got in sides {
                            let Some(got) = got else { continue };
                            let want = match what {
                                "identity" => x,
                                "absorbing" => e,
                                _ => 0,
                            };
                            assert_eq!(got, want, "{name} {what} x={x} e={e} at {bits} bits");
                        }
                    }
                }
                for x in all.clone() {
                    let got = eval(name, x, x, bits);
                    match (alg.same, got) {
                        (Same::Operand, Some(g)) => assert_eq!(g, x, "{name} x={x}"),
                        (Same::Zero, Some(g)) => assert_eq!(g, 0, "{name} x={x}"),
                        _ => {}
                    }
                }
                for a in all.clone() {
                    for b in all.clone() {
                        if alg.commutative {
                            assert_eq!(
                                eval(name, a, b, bits),
                                eval(name, b, a, bits),
                                "{name} commutes at {bits} bits"
                            );
                        }
                        if alg.associative {
                            for c in all.clone() {
                                let left = eval(name, eval(name, a, b, bits).unwrap(), c, bits);
                                let right = eval(name, a, eval(name, b, c, bits).unwrap(), bits);
                                assert_eq!(left, right, "{name} associates ({a} {b} {c}) at {bits} bits");
                            }
                        }
                    }
                }
            }
        }
    }

    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn after(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    const RUN: &str = "simplify, verify-structure, verify-types";

    fn count(text: &str, op: &str) -> usize {
        text.matches(op).count()
    }

    #[test]
    fn a_constant_goes_to_the_right() {
        let src = "func.func @f(%x: i32) -> i32 {\n %c = arith.constant 3 : i32\n %r = arith.addi %c, %x : i32\n func.return %r : i32\n}";
        let text = after(src, RUN);
        assert!(text.contains("arith.addi %x, %c"), "{text}");
    }

    #[test]
    fn a_chain_of_one_associative_op_folds_its_constants() {
        let src = "func.func @f(%x: i32) -> i32 {\n %a = arith.constant 1 : i32\n %b = arith.constant 2 : i32\n %c = arith.constant 3 : i32\n \
            %r1 = arith.addi %x, %a : i32\n %r2 = arith.addi %r1, %b : i32\n %r3 = arith.addi %r2, %c : i32\n func.return %r3 : i32\n}";
        let text = after(src, RUN);
        assert_eq!(count(&text, "arith.addi"), 1, "{text}");
        assert!(text.contains("arith.constant 6 : i32"), "{text}");
    }

    #[test]
    fn a_product_a_maximum_and_a_mask_fold_the_same_way() {
        let src = "func.func @f(%x: i32) -> (i32, i32, i32) {\n %a = arith.constant 2 : i32\n %b = arith.constant 5 : i32\n \
            %m1 = arith.muli %x, %a : i32\n %m2 = arith.muli %m1, %b : i32\n \
            %x1 = arith.maxsi %x, %a : i32\n %x2 = arith.maxsi %x1, %b : i32\n \
            %k = arith.constant 6 : i32\n %l = arith.constant 3 : i32\n %n1 = arith.andi %x, %k : i32\n %n2 = arith.andi %n1, %l : i32\n func.return %m2, %x2, %n2 : i32, i32, i32\n}";
        let text = after(src, RUN);
        assert_eq!(count(&text, "arith.muli"), 1, "{text}");
        assert_eq!(count(&text, "arith.maxsi"), 1, "{text}");
        assert_eq!(count(&text, "arith.andi"), 1, "{text}");
        assert!(text.contains("arith.constant 10 : i32"), "{text}");
        assert!(text.contains("arith.constant 2 : i32"), "{text}");
    }

    /// Masks that share no bit: the chain is zero, by the row, whatever `x` is.
    #[test]
    fn masks_with_nothing_in_common_make_zero() {
        let src = "func.func @f(%x: i32) -> i32 {\n %a = arith.constant 2 : i32\n %b = arith.constant 5 : i32\n \
            %n1 = arith.andi %x, %a : i32\n %n2 = arith.andi %n1, %b : i32\n func.return %n2 : i32\n}";
        let text = after(src, RUN);
        assert_eq!(count(&text, "arith.andi"), 0, "{text}");
        assert!(text.contains("arith.constant 0 : i32"), "{text}");
    }

    #[test]
    fn an_add_and_a_subtract_of_constants_fold_together() {
        let src = "func.func @f(%x: i32) -> i32 {\n %a = arith.constant 3 : i32\n %b = arith.constant 5 : i32\n \
            %r1 = arith.subi %x, %a : i32\n %r2 = arith.addi %r1, %b : i32\n func.return %r2 : i32\n}";
        let text = after(src, RUN);
        assert_eq!(count(&text, "arith.addi"), 1, "{text}");
        assert_eq!(count(&text, "arith.subi"), 0, "{text}");
        assert!(text.contains("arith.constant 2 : i32"), "{text}");
    }

    #[test]
    fn two_negations_by_xor_are_the_value() {
        let src = "func.func @f(%x: i32) -> i32 {\n %m = arith.constant -1 : i32\n %a = arith.xori %x, %m : i32\n %b = arith.xori %a, %m : i32\n func.return %b : i32\n}";
        let text = after(src, RUN);
        assert!(text.contains("func.return %x : i32"), "{text}");
        assert_eq!(count(&text, "arith.xori"), 0, "{text}");
    }

    #[test]
    fn a_chain_somebody_else_reads_is_left_alone() {
        let src = "func.func @f(%x: i32) -> (i32, i32) {\n %a = arith.constant 1 : i32\n %b = arith.constant 2 : i32\n \
            %r1 = arith.addi %x, %a : i32\n %r2 = arith.addi %r1, %b : i32\n func.return %r1, %r2 : i32, i32\n}";
        let text = after(src, RUN);
        assert_eq!(count(&text, "arith.addi"), 2, "{text}");
    }

    #[test]
    fn floats_and_index_keep_their_chains() {
        let src = "func.func @f(%x: f32, %i: index) -> (f32, index) {\n %a = arith.constant 1.0 : f32\n %b = arith.constant 2.0 : f32\n \
            %p = arith.constant 1 : index\n %q = arith.constant 2 : index\n \
            %f1 = arith.addf %x, %a : f32\n %f2 = arith.addf %f1, %b : f32\n \
            %i1 = arith.addi %i, %p : index\n %i2 = arith.addi %i1, %q : index\n func.return %f2, %i2 : f32, index\n}";
        let text = after(src, RUN);
        assert_eq!(count(&text, "arith.addf"), 2, "{text}");
        assert_eq!(count(&text, "arith.addi"), 2, "{text}");
    }

    #[test]
    fn the_elements_of_a_row_leave_a_value_alone_at_any_width() {
        let src = "func.func @f(%x: i8, %y: i8) -> (i8, i8, i8, i8) {\n %lo = arith.constant -128 : i8\n %hi = arith.constant 127 : i8\n %ones = arith.constant -1 : i8\n %one = arith.constant 1 : i8\n \
            %a = arith.maxsi %x, %lo : i8\n %b = arith.minsi %y, %hi : i8\n %c = arith.andi %x, %ones : i8\n %d = arith.remui %y, %one : i8\n func.return %a, %b, %c, %d : i8, i8, i8, i8\n}";
        let text = after(src, RUN);
        assert!(text.contains("func.return %x, %y, %x, %"), "{text}");
        assert_eq!(count(&text, "arith.max"), 0, "{text}");
        assert_eq!(count(&text, "arith.min"), 0, "{text}");
        assert_eq!(count(&text, "arith.rem"), 0, "{text}");
    }

    #[test]
    fn the_elements_of_a_width() {
        let w = Width::Fixed(8);
        assert!(is_elem(&Integer::from(-1), Elem::AllOnes, w));
        assert!(is_elem(&Integer::from(255), Elem::AllOnes, w));
        assert!(is_elem(&Integer::from(-128), Elem::SignedMin, w));
        assert!(is_elem(&Integer::from(127), Elem::SignedMax, w));
        assert!(!is_elem(&Integer::from(127), Elem::SignedMin, w));
        // one bit: the signed range is -1 to 0
        let one = Width::Fixed(1);
        assert!(is_elem(&Integer::from(1), Elem::SignedMin, one));
        assert!(is_elem(&Integer::from(0), Elem::SignedMax, one));
        // `index` knows no width
        assert!(is_elem(&Integer::from(0), Elem::Zero, Width::Index));
        assert!(!is_elem(&Integer::from(-1), Elem::AllOnes, Width::Index));
    }

    /// A chain of float ops folds its constants only when both ops say `reassoc` (the grouping changes the rounding); a constant moves to the right either way.
    #[test]
    fn float_chains_fold_under_reassoc_only() {
        use std::sync::Arc;

        use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

        use crate::parser::{pass::{PassManager, PassRegistry, Pipeline}, passes::register_standard};
        let run_with = |flags: &str, first: &str| {
            let src = format!(
                "func.func @f(%x: f32) -> f32 {{\n %a = arith.constant 0.5 : f32\n %b = arith.constant 0.25 : f32\n %s = arith.addf {first} {flags} : f32\n %t = arith.addf %s, %b {flags} : f32\n func.return %t : f32\n}}"
            );
            let mut c = crate::testing::convert::run(&src);
            assert!(!c.has_error, "{}", c.diagnostics);
            let capture = StringConsumer::new();
            let consumer: Arc<dyn Consumer> = capture.clone();
            let codes = dark_lang_diagnostics::code_registry();
            let mut registry = PassRegistry::new();
            register_standard(&mut registry);
            let mut manager = PassManager::new();
            manager.set_pipeline(Pipeline::parse("fold-constants", &registry).unwrap()).keep_going(true);
            manager.run(&c.ctx, &mut c.module, &consumer, &codes).expect("folds");
            let mut text = String::new();
            crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
            text
        };
        let flagged = run_with("{fastmath = \"reassoc\"}", "%x, %a");
        assert_eq!(flagged.matches("arith.addf").count(), 1, "{flagged}");
        assert!(flagged.contains("0.75"), "{flagged}");
        let plain = run_with("", "%x, %a");
        assert_eq!(plain.matches("arith.addf").count(), 2, "{plain}");
        // the constant on the left is moved to the right first
        let left = run_with("{fastmath = \"reassoc\"}", "%a, %x");
        assert_eq!(left.matches("arith.addf").count(), 1, "{left}");
    }

    /// The flags that say no NaN, no infinity, no signed zero and an allowed reciprocal license `x - x`, `x * 0` and `x / c` as a product.
    #[test]
    fn float_flags_license_their_rewrites() {
        use std::sync::Arc;

        use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

        use crate::parser::{pass::{PassManager, PassRegistry, Pipeline}, passes::register_standard};
        let run_with = |body: &str| {
            let src = format!("func.func @f(%x: f32) -> f32 {{\n{body}\n}}");
            let mut c = crate::testing::convert::run(&src);
            assert!(!c.has_error, "{}", c.diagnostics);
            let capture = StringConsumer::new();
            let consumer: Arc<dyn Consumer> = capture.clone();
            let codes = dark_lang_diagnostics::code_registry();
            let mut registry = PassRegistry::new();
            register_standard(&mut registry);
            let mut manager = PassManager::new();
            manager.set_pipeline(Pipeline::parse("fold-constants", &registry).unwrap()).keep_going(true);
            manager.run(&c.ctx, &mut c.module, &consumer, &codes).expect("folds");
            let mut text = String::new();
            crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
            text
        };
        let sub = |flags: &str| run_with(&format!(" %d = arith.subf %x, %x {flags} : f32\n func.return %d : f32"));
        assert!(!sub("{fastmath = \"nnan,ninf\"}").contains("arith.subf"));
        assert!(sub("{fastmath = \"nnan\"}").contains("arith.subf"));
        assert!(sub("").contains("arith.subf"));
        let times = |flags: &str| run_with(&format!(" %z = arith.constant 0.0 : f32\n %d = arith.mulf %x, %z {flags} : f32\n func.return %d : f32"));
        assert!(!times("{fastmath = \"nnan,ninf,nsz\"}").contains("arith.mulf"));
        assert!(times("{fastmath = \"nnan,ninf\"}").contains("arith.mulf"));
        let div = |flags: &str| run_with(&format!(" %c = arith.constant 4.0 : f32\n %d = arith.divf %x, %c {flags} : f32\n func.return %d : f32"));
        let t = div("{fastmath = \"arcp\"}");
        assert!(t.contains("arith.mulf") && !t.contains("arith.divf") && t.contains("0.25"), "{t}");
        assert!(div("").contains("arith.divf"));
    }

    /// Under `contract`, a sum of a product that nothing else reads is one `math.fma`; without it, or when the product is read elsewhere, it is not.
    #[test]
    fn contract_fuses_a_product_and_a_sum() {
        use std::sync::Arc;

        use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

        use crate::parser::{pass::{PassManager, PassRegistry, Pipeline}, passes::register_standard};
        let run_with = |body: &str| {
            let src = format!("func.func @f(%x: f32, %y: f32, %z: f32) -> f32 {{\n{body}\n}}");
            let mut c = crate::testing::convert::run(&src);
            assert!(!c.has_error, "{}", c.diagnostics);
            let capture = StringConsumer::new();
            let consumer: Arc<dyn Consumer> = capture.clone();
            let codes = dark_lang_diagnostics::code_registry();
            let mut registry = PassRegistry::new();
            register_standard(&mut registry);
            let mut manager = PassManager::new();
            manager.set_pipeline(Pipeline::parse("simplify-patterns, symbol-dce", &registry).unwrap()).keep_going(true);
            manager.run(&c.ctx, &mut c.module, &consumer, &codes).expect("runs");
            let mut text = String::new();
            crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
            text
        };
        let body = |f: &str| format!(" %p = arith.mulf %x, %y {f} : f32\n %s = arith.addf %z, %p {f} : f32\n func.return %s : f32");
        let fused = run_with(&body("{fastmath = \"contract\"}"));
        assert!(fused.contains("math.fma") && !fused.contains("arith.mulf"), "{fused}");
        assert!(run_with(&body("")).contains("arith.mulf"));
        let kept = run_with(&body("{fastmath = \"contract,nnan\"}"));
        assert!(kept.lines().any(|l| l.contains("math.fma") && l.contains("nnan")), "{kept}");
        let reordered = run_with(&body("{fastmath = \"reassoc,contract\"}"));
        assert!(!reordered.contains("math.fma") && reordered.contains("reassoc"), "{reordered}");
        let shared = run_with(" %p = arith.mulf %x, %y {fastmath = \"contract\"} : f32\n %s = arith.addf %z, %p {fastmath = \"contract\"} : f32\n %t = arith.addf %s, %p : f32\n func.return %t : f32");
        assert!(shared.contains("arith.mulf"), "{shared}");
    }

    /// `reassoc` takes a constant out of the middle of a chain so it folds; `afn` lets a power by 0.5 be a root and `1 / sqrt` a reciprocal root.
    #[test]
    fn float_chains_and_functions_under_reassoc_and_afn() {
        use std::sync::Arc;

        use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

        use crate::parser::{pass::{PassManager, PassRegistry, Pipeline}, passes::register_standard};
        let run_with = |body: &str| {
            let src = format!("func.func @f(%x: f32, %y: f32) -> f32 {{\n{body}\n}}");
            let mut c = crate::testing::convert::run(&src);
            assert!(!c.has_error, "{}", c.diagnostics);
            let capture = StringConsumer::new();
            let consumer: Arc<dyn Consumer> = capture.clone();
            let codes = dark_lang_diagnostics::code_registry();
            let mut registry = PassRegistry::new();
            register_standard(&mut registry);
            let mut manager = PassManager::new();
            manager.set_pipeline(Pipeline::parse("fold-constants, symbol-dce", &registry).unwrap()).keep_going(true);
            manager.run(&c.ctx, &mut c.module, &consumer, &codes).expect("runs");
            let mut text = String::new();
            crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
            text
        };
        let chain = |f: &str| {
            run_with(&format!(" %a = arith.constant 0.5 : f32\n %b = arith.constant 0.25 : f32\n %s = arith.addf %x, %a {f} : f32\n %t = arith.addf %s, %y {f} : f32\n %u = arith.addf %t, %b {f} : f32\n func.return %u : f32"))
        };
        let t = chain("{fastmath = \"reassoc\"}");
        assert_eq!(t.matches("arith.addf").count(), 2, "{t}");
        assert!(t.contains("0.75"), "{t}");
        assert_eq!(chain("").matches("arith.addf").count(), 3);
        let pow = |e: &str, f: &str| run_with(&format!(" %e = arith.constant {e} : f32\n %r = math.powf %x, %e {f} : f32\n func.return %r : f32"));
        let t = pow("0.5", "{fastmath = \"afn\"}");
        assert!(t.contains("math.sqrt") && !t.contains("math.powf"), "{t}");
        assert!(pow("0.5", "").contains("math.powf"));
        let t = run_with(" %one = arith.constant 1.0 : f32\n %s = math.sqrt %x : f32\n %r = arith.divf %one, %s {fastmath = \"afn\"} : f32\n func.return %r : f32");
        assert!(t.contains("math.rsqrt") && !t.contains("arith.divf"), "{t}");
    }

    /// `x + x` is `x * 2` always; under `reassoc` multiples of one value are one multiple, and a common factor comes out of a sum.
    #[test]
    fn repeated_terms_and_common_factors_under_reassoc() {
        use std::sync::Arc;

        use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

        use crate::parser::{pass::{PassManager, PassRegistry, Pipeline}, passes::register_standard};
        let run_with = |body: &str| {
            let src = format!("func.func @f(%x: f32, %y: f32, %z: f32) -> f32 {{\n{body}\n}}");
            let mut c = crate::testing::convert::run(&src);
            assert!(!c.has_error, "{}", c.diagnostics);
            let capture = StringConsumer::new();
            let consumer: Arc<dyn Consumer> = capture.clone();
            let codes = dark_lang_diagnostics::code_registry();
            let mut registry = PassRegistry::new();
            register_standard(&mut registry);
            let mut manager = PassManager::new();
            manager.set_pipeline(Pipeline::parse("fold-constants, symbol-dce", &registry).unwrap()).keep_going(true);
            manager.run(&c.ctx, &mut c.module, &consumer, &codes).expect("runs");
            let mut text = String::new();
            crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
            text
        };
        // x + x, with no flag
        let t = run_with(" %s = arith.addf %x, %x : f32\n func.return %s : f32");
        assert!(t.contains("arith.mulf") && !t.contains("arith.addf"), "{t}");
        let f = "{fastmath = \"reassoc\"}";
        // x + x + x is 3x
        let t = run_with(&format!(" %s = arith.addf %x, %x {f} : f32\n %t = arith.addf %s, %x {f} : f32\n func.return %t : f32"));
        assert!(t.contains("3.0") && t.matches("arith.mulf").count() == 1 && !t.contains("arith.addf"), "{t}");
        // x*y + x*z is x*(y + z)
        let t = run_with(&format!(" %p = arith.mulf %x, %y {f} : f32\n %q = arith.mulf %x, %z {f} : f32\n %s = arith.addf %p, %q {f} : f32\n func.return %s : f32"));
        assert!(t.matches("arith.mulf").count() == 1 && t.matches("arith.addf").count() == 1, "{t}");
        // without the flag the products stay
        let t = run_with(" %p = arith.mulf %x, %y : f32\n %q = arith.mulf %x, %z : f32\n %s = arith.addf %p, %q : f32\n func.return %s : f32");
        assert!(t.matches("arith.mulf").count() == 2, "{t}");
    }
}
