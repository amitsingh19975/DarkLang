//! What the code shows of a value: constants, the sum of known pieces, the interval an index lies in (from its width, a mask, a loop that counts to a
//! bound, `{range}`), and whether two values are made by the same ops.

use super::*;

/// The value of an `arith.constant`.
pub(super) fn constant(rw: &Rw<'_, '_>, v: ValueId) -> Option<i128> {
    let ValueDef::OpResult { op } = rw.module().value(v).def else {
        return None;
    };
    if rw.m().name(op) != "arith.constant" {
        return None;
    }
    fn int(rw: &Rw<'_, '_>, a: &AttrValue) -> Option<i128> {
        match a {
            AttrValue::Int(id, _) => rw.module().get_int(*id),
            AttrValue::Typed { value, .. } => rw.ctx().get_attr(*value).and_then(|v| int(rw, v)),
            _ => None,
        }
    }
    int(rw, rw.m().attr(op, "value")?)
}

pub(super) fn def_op(rw: &Rw<'_, '_>, v: ValueId) -> Option<OpId> {
    match rw.module().value(v).def {
        ValueDef::OpResult { op } => Some(op),
        _ => None,
    }
}

/// The predicate of an `arith.cmpi`.
pub(super) fn predicate(rw: &Rw<'_, '_>, op: OpId) -> Option<&'static str> {
    const NAMES: [&str; 10] = [
        "eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge",
    ];
    match rw.m().attr(op, "predicate")? {
        AttrValue::Id(id, _) => NAMES
            .iter()
            .copied()
            .find(|n| *n == rw.module().get_ident(*id)),
        AttrValue::Str(id, _) => NAMES
            .iter()
            .copied()
            .find(|n| *n == rw.module().get_string(*id)),
        AttrValue::Int(id, _) => NAMES
            .get(usize::try_from(rw.module().get_int(*id)?).ok()?)
            .copied(),
        _ => None,
    }
}

/// The blocks that branch to `block`, with the values each passes.
pub(super) fn incoming(
    rw: &Rw<'_, '_>,
    block: BlockId,
) -> Vec<(BlockId, OpId, usize, Vec<ValueId>)> {
    let region = rw.module().block(block).parent;
    let mut out = Vec::new();
    for b in rw.blocks_of(region) {
        let Some(term) = rw.terminator(b) else {
            continue;
        };
        for (i, s) in rw.module().op(term).successors.iter().enumerate() {
            if s.block == block {
                out.push((b, term, i, s.args.iter().map(|u| u.value).collect()));
            }
        }
    }
    out
}

/// An interval of integers; a missing end is unknown.
#[derive(Clone, Copy, Default)]
pub(super) struct Interval {
    pub(super) lo: Option<i128>,
    pub(super) hi: Option<i128>,
}

impl Interval {
    pub(super) fn exact(n: i128) -> Interval {
        Interval {
            lo: Some(n),
            hi: Some(n),
        }
    }
    pub(super) fn within(self, lo: i128, hi: i128) -> bool {
        matches!((self.lo, self.hi), (Some(a), Some(b)) if a >= lo && b <= hi)
    }
}

/// The upper bound the branches that lead to `at` give `value`: the entry of the block is the true side of `value < bound` (or `<=`), with a constant bound.
/// Walks up through blocks that have one way in, following the value through the block arguments the branches pass.
pub(super) fn guard_upper(rw: &Rw<'_, '_>, value: ValueId, at: BlockId) -> Option<i128> {
    let (mut value, mut block) = (value, at);
    for _ in 0..8 {
        let ways = incoming(rw, block);
        let [(pred, term, which, args)] = &ways[..] else {
            return None;
        };
        // the value, as the predecessor knew it
        if let ValueDef::BlockArg {
            block: owner,
            index,
        } = rw.module().value(value).def
        {
            if owner == block {
                value = *args.get(index as usize)?;
            }
        }
        if rw.m().name(*term) == "cf.cond_br" {
            let cond = rw.module().op(*term).operands.first()?.value;
            if let Some(cmp) = def_op(rw, cond).filter(|&c| rw.m().name(c) == "arith.cmpi") {
                let (l, r) = (
                    rw.module().op(cmp).operands.first()?.value,
                    rw.module().op(cmp).operands.get(1)?.value,
                );
                let p = predicate(rw, cmp)?;
                // `value < bound` on the true side, `value >= bound` on the false side, and the mirrored forms
                let upper = match (p, *which, l == value, r == value) {
                    ("slt" | "ult", 0, true, _) => constant(rw, r).map(|b| b - 1),
                    ("sle" | "ule", 0, true, _) => constant(rw, r),
                    ("sgt" | "ugt", 0, _, true) => constant(rw, l).map(|b| b - 1),
                    ("sge" | "uge", 0, _, true) => constant(rw, l),
                    ("sge" | "uge", 1, true, _) => constant(rw, r).map(|b| b - 1),
                    ("sle" | "ule", 1, _, true) => constant(rw, l).map(|b| b - 1),
                    _ => None,
                };
                if upper.is_some() {
                    return upper;
                }
            }
        }
        block = *pred;
    }
    None
}

/// What is known of `value` where it is used in `at`: constants and their sums, and the counter of a loop that counts up from constants.
pub(super) fn interval(rw: &Rw<'_, '_>, value: ValueId, at: BlockId, depth: usize) -> Interval {
    if depth > 8 {
        return Interval::default();
    }
    if let Some(n) = constant(rw, value) {
        return Interval::exact(n);
    }
    let mut known = Interval::default();
    match rw.module().value(value).def {
        ValueDef::OpResult { op } => {
            let operands: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            match rw.m().name(op) {
                "arith.index_cast" | "arith.extui" | "arith.extsi" | "arith.index_castui" => {
                    if let Some(&inner) = operands.first() {
                        known = interval(rw, inner, at, depth + 1);
                        // an integer of `w` bits is within its width, whatever the value
                        if let Some(Type::Integer(w)) = rw
                            .ctx()
                            .get_type(rw.module().value(inner).ty.base())
                            .cloned()
                        {
                            let signed = rw.m().name(op) == "arith.extsi"
                                || rw.m().name(op) == "arith.index_cast";
                            if w >= 1 && w <= 64 {
                                let (lo, hi) = if signed {
                                    (-(1i128 << (w - 1)), (1i128 << (w - 1)) - 1)
                                } else {
                                    (0, (1i128 << w) - 1)
                                };
                                known = Interval {
                                    lo: Some(known.lo.map_or(lo, |l| l.max(lo))),
                                    hi: Some(known.hi.map_or(hi, |h| h.min(hi))),
                                };
                            }
                        }
                    }
                }
                // the remainder by a constant, and a mask with one, are below it
                "arith.remui" => {
                    if let Some(c) = operands
                        .get(1)
                        .and_then(|&d| constant(rw, d))
                        .filter(|c| *c > 0)
                    {
                        known = Interval {
                            lo: Some(0),
                            hi: Some(c - 1),
                        };
                    }
                }
                "arith.andi" => {
                    let mask = operands
                        .iter()
                        .find_map(|&m| constant(rw, m))
                        .filter(|c| *c >= 0);
                    if let Some(c) = mask {
                        known = Interval {
                            lo: Some(0),
                            hi: Some(c),
                        };
                    }
                }
                "arith.addi" => {
                    let (a, b) = (
                        interval(rw, operands[0], at, depth + 1),
                        interval(rw, operands[1], at, depth + 1),
                    );
                    known = Interval {
                        lo: a.lo.zip(b.lo).map(|(x, y)| x + y),
                        hi: a.hi.zip(b.hi).map(|(x, y)| x + y),
                    };
                }
                "arith.muli" => {
                    let (a, b) = (
                        interval(rw, operands[0], at, depth + 1),
                        interval(rw, operands[1], at, depth + 1),
                    );
                    if let (Some(a0), Some(a1), Some(b0), Some(b1)) = (a.lo, a.hi, b.lo, b.hi) {
                        let products = [a0 * b0, a0 * b1, a1 * b0, a1 * b1];
                        known = Interval {
                            lo: products.iter().copied().min(),
                            hi: products.iter().copied().max(),
                        };
                    }
                }
                _ => {}
            }
        }
        ValueDef::BlockArg { block, index } => {
            let ways = incoming(rw, block);
            if ways.len() == 1 {
                // one way in: what comes in
                if let Some(&v) = ways[0].3.get(index as usize) {
                    known = interval(rw, v, ways[0].0, depth + 1);
                }
            } else if ways.len() > 1 {
                // a loop's counter: it comes in as constants and steps up by constants, so it never goes below the smallest start
                let mut lo: Option<i128> = None;
                let mut ok = true;
                for (from, _, _, args) in &ways {
                    let Some(&v) = args.get(index as usize) else {
                        ok = false;
                        break;
                    };
                    let stepped = def_op(rw, v)
                        .filter(|&o| rw.m().name(o) == "arith.addi")
                        .and_then(|o| {
                            let (a, b) = (
                                rw.module().op(o).operands[0].value,
                                rw.module().op(o).operands[1].value,
                            );
                            let step = if a == value {
                                constant(rw, b)
                            } else if b == value {
                                constant(rw, a)
                            } else {
                                None
                            };
                            step.filter(|s| *s >= 0)
                        });
                    if stepped.is_some() {
                        continue;
                    }
                    match interval(rw, v, *from, depth + 1).lo {
                        Some(start) => lo = Some(lo.map_or(start, |l| l.min(start))),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    known.lo = lo;
                }
            }
        }
        _ => {}
    }
    // what the program says about it: `{range = [lo, hi]}` on the op that made it
    if let Some(op) = def_op(rw, value) {
        if let Some(AttrValue::List(bounds, _)) = rw.m().attr(op, "range") {
            let num = |a: &AttrValue| match a {
                AttrValue::Int(id, _) => rw.module().get_int(*id),
                AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value) {
                    Some(AttrValue::Int(id, _)) => rw.module().get_int(*id),
                    _ => None,
                },
                _ => None,
            };
            if let [lo, hi] = &bounds[..] {
                if let (Some(lo), Some(hi)) = (num(lo), num(hi)) {
                    known = Interval {
                        lo: Some(known.lo.map_or(lo, |l| l.max(lo))),
                        hi: Some(known.hi.map_or(hi, |h| h.min(hi))),
                    };
                }
            }
        }
    }
    // the branches that lead here may bound it from above
    if known.hi.is_none()
        || known
            .hi
            .is_some_and(|h| guard_upper(rw, value, at).is_some_and(|g| g < h))
    {
        if let Some(g) = guard_upper(rw, value, at) {
            known.hi = Some(known.hi.map_or(g, |h| h.min(g)));
        }
    }
    known
}

/// Whether `later` can run after `earlier` has: after it in the same block, or in a block reachable from where `earlier` is.
pub(super) fn runs_after(rw: &Rw<'_, '_>, earlier: OpId, later: OpId) -> bool {
    let (b0, b1) = (rw.module().op(earlier).parent, rw.module().op(later).parent);
    if b0 == b1 {
        let mut at = rw.module().op(earlier).next;
        while at.is_valid() {
            if at == later {
                return true;
            }
            at = rw.module().op(at).next;
        }
    }
    // through the branches
    let mut seen: AHashSet<BlockId> = AHashSet::new();
    let mut work = vec![b0];
    while let Some(b) = work.pop() {
        let Some(term) = rw.terminator(b) else {
            continue;
        };
        for s in &rw.module().op(term).successors {
            if s.block == b1 {
                return true;
            }
            if seen.insert(s.block) {
                work.push(s.block);
            }
        }
    }
    false
}

/// Whether `call` is one of the pass's own (`__internal_dark_check`, `__internal_dark_index`, `__internal_dark_escape`): they look at a block, they do not free it.
pub(super) fn is_check_call(rw: &Rw<'_, '_>, call: OpId) -> bool {
    let Some(AttrValue::SymbolRef(path, _)) = rw.m().attr(call, "callee") else {
        return false;
    };
    path.last()
        .is_some_and(|id| [CHECK, INDEX, ESCAPE, BOUNDS].contains(&rw.module().get_ident(*id)))
}

/// Whether two values are the same one, or are made by the same pure ops from the same values (the pass makes the address of each access again).
pub(super) fn same_value(rw: &Rw<'_, '_>, a: ValueId, b: ValueId, depth: usize) -> bool {
    if a == b {
        return true;
    }
    if depth == 0 || rw.module().value(a).ty != rw.module().value(b).ty {
        return false;
    }
    let (Some(x), Some(y)) = (def_op(rw, a), def_op(rw, b)) else {
        return false;
    };
    let (dx, dy) = (rw.module().op(x), rw.module().op(y));
    let name = rw.m().name(x);
    if dx.name != dy.name
        || !(name.starts_with("arith.")
            || matches!(name, "llvm.getelementptr" | "llvm.inttoptr" | "memref.extract_aligned_pointer_as_index" | "memref.extract_strided_metadata" | "memref.dim"))
        || dx.attrs != dy.attrs
        || dx.operands.len() != dy.operands.len()
        || !dx.regions.is_empty()
    {
        return false;
    }
    dx.operands
        .iter()
        .zip(dy.operands.iter())
        .all(|(p, q)| same_value(rw, p.value, q.value, depth - 1))
}

pub(super) fn is_check_name(name: &str) -> bool {
    [CHECK, INDEX, ESCAPE, BOUNDS].contains(&name)
}
