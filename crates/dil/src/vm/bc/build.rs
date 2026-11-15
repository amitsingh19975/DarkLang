use super::*;

/// An op the dialect runs (see [`Op::Slow`]): arithmetic and memory ops on the numbers the engine holds, which are not run by an op of its own (a division by
/// a value, a shift by one, a conversion that can fail, an `f80`).
fn slow_op(
    fc: &code::FuncCode,
    module: &crate::parser::ir::module::Module,
    instr: &code::Instr,
    block: usize,
    index: usize,
    slow: &mut Vec<SlowSite>,
) -> Option<Op> {
    let data = module.op(instr.op);
    let name = module.get_string(data.name);
    // anything with parts of its own, or that is not arithmetic on numbers, is the first interpreter's
    if !data.regions.is_empty()
        || !data.successors.is_empty()
        || instr.dialect.is_none()
        || !(name.starts_with("arith.")
            || name.starts_with("math.")
            || matches!(
                name,
                "llvm.load"
                    | "llvm.store"
                    | "llvm.getelementptr"
                    | "llvm.ptrtoint"
                    | "llvm.inttoptr"
                    | "llvm.atomicrmw"
                    | "llvm.mlir.addressof"
            )
            || name.starts_with("vector.")
            || name.starts_with("union."))
    {
        return None;
    }
    let operands = data.operands.iter().map(|u| fc.slot(u.value)).collect::<Option<Vec<_>>>()?;
    let results = data.results.iter().map(|&(r, _)| fc.slot(r)).collect::<Option<Vec<_>>>()?;
    slow.push(SlowSite { op: instr.op, block: block as u32, index: index as u32, operands, results });
    Some(Op::Slow { site: (slow.len() - 1) as u32 })
}


/// How an aggregate of numbers groups its words (`None` for anything else in it: a union, a packed struct, a wide integer, a vector, an array of unknown length).
fn shape_of(ctx: &crate::parser::ir::context::Context, ty: crate::parser::ir::ids::TypeId) -> Option<Shape> {
    use crate::parser::ir::types::{AggKind, Repr};
    Some(match ctx.get_type(ty.base())? {
        Type::Integer(1..=64) | Type::Index | Type::Ptr => Shape::Leaf(Ty::Int),
        Type::Float(FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64) => Shape::Leaf(Ty::Float),
        Type::Aggregate { kind: AggKind::Struct, fields, repr: Repr::C | Repr::Reorder } => {
            Shape::Group(fields.iter().map(|f| shape_of(ctx, f.ty)).collect::<Option<_>>()?)
        }
        Type::Array { elem, len } => {
            let n = len.value()?;
            (n <= 4096).then_some(())?;
            Shape::Group((0..n).map(|_| shape_of(ctx, *elem)).collect::<Option<_>>()?)
        }
        _ => return None,
    })
}

/// The first word and the number of words of each part of an aggregate.
fn ranges(shape: &Shape) -> Vec<(u32, u32)> {
    let Shape::Group(items) = shape else { return Vec::new() };
    let mut at = 0;
    items
        .iter()
        .map(|s| {
            let n = s.leaves() as u32;
            at += n;
            (at - n, n)
        })
        .collect()
}

impl Vm {
    pub(super) fn build_bc(&self, unit: &Arc<Unit>, func: OpId, id: FuncId, fc: Arc<code::FuncCode>) -> Option<Arc<Bc>> {
        if fc.uses_stack {
            return None;
        }
        let module = &unit.module;
        let ctx = &unit.ctx;
        let own_name: Arc<str> = crate::vm::name_of(unit, func).into();
        // the constants (each value is made once): what makes a divisor or a shift amount known
        let mut consts: std::collections::HashMap<usize, i64> = std::collections::HashMap::new();
        for b in &fc.blocks {
            for i in &b.instrs {
                if let Some(Fast::Const { dst, value }) = &i.fast {
                    match value {
                        Value::Int(n) => {
                            consts.insert(*dst, *n);
                        }
                        Value::Float(f) => {
                            consts.insert(*dst, f.to_bits() as i64);
                        }
                        _ => return None,
                    }
                }
            }
        }
        // what each slot holds, from the types of the values: numbers only, and a wide integer takes a second word (a slot after the function's own)
        let mut ty = vec![Ty::Int; fc.slots];
        let mut hi = vec![NONE; fc.slots];
        let mut total = fc.slots;
        let mut nboxed = 0u32;
        let mut aggs: Vec<Shape> = Vec::new();
        for &(v, slot) in &fc.defined {
            ty[slot] = match ctx.get_type(module.value(v).ty.base())? {
                Type::Integer(1..=64) | Type::Index | Type::Ptr => Ty::Int,
                Type::Integer(bits @ 65..=128) => {
                    hi[slot] = total as u32;
                    total += 1;
                    Ty::Wide(*bits)
                }
                // too big for words: a value of its own
                Type::Integer(129..) | Type::Float(FloatKind::F80 | FloatKind::F128) => {
                    hi[slot] = nboxed;
                    nboxed += 1;
                    Ty::Boxed
                }
                Type::Float(FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64) => Ty::Float,
                // a vector or a union is a value of its own, and the dialect that made it runs what is done to it
                Type::Vector { .. } | Type::Aggregate { kind: crate::parser::ir::types::AggKind::Union, .. } => {
                    hi[slot] = nboxed;
                    nboxed += 1;
                    Ty::Boxed
                }
                // a struct or an array of numbers: its numbers are slots of their own
                Type::Aggregate { .. } | Type::Array { .. } => {
                    let shape = shape_of(ctx, module.value(v).ty)?;
                    hi[slot] = total as u32;
                    total += shape.leaves();
                    aggs.push(shape);
                    Ty::Agg(aggs.len() as u32 - 1)
                }
                _ => return None,
            };
        }
        // the wide constants too (a divisor or a shift amount may be one)
        let mut wconsts: std::collections::HashMap<usize, u128> = std::collections::HashMap::new();
        for b in &fc.blocks {
            for i in &b.instrs {
                let data = module.op(i.op);
                if i.fast.is_none() && module.get_string(data.name) == "arith.constant" {
                    if let Some(&(r, _)) = data.results.first() {
                        if let (Some(slot), Some(n)) = (fc.slot(r), code::attr_integer(ctx, module, i.op, "value")) {
                            if matches!(ty[slot], Ty::Wide(_)) {
                                wconsts.insert(slot, n.to_u128_wrapping());
                            }
                        }
                    }
                }
            }
        }
        // (a slot as the pair of words it is)
        let pair = |s: usize| (s as u32, hi[s]);
        let mut ops: Vec<Op> = Vec::new();
        let mut block_pc: Vec<u32> = vec![0; fc.blocks.len()];
        let mut sites: Vec<Site> = Vec::new();
        // the edges are made once every block has its place: (op index, which edge) patched at the end
        let mut patches: Vec<(usize, u8, usize)> = Vec::new();
        let mut origin: Vec<(u32, u32)> = Vec::new();
        let mut slow: Vec<SlowSite> = Vec::new();
        let mut ret: Option<Ty> = None;
        let u = |s: usize| s as u32;
        for (bi, block) in fc.blocks.iter().enumerate() {
            block_pc[bi] = ops.len() as u32;
            for (ii, instr) in block.instrs.iter().enumerate() {
                let Some(fast) = instr.fast.as_ref() else {
                    // an op the first interpreter runs through its dialect: a wide integer or a small float is made here
                    let data = module.op(instr.op);
                    if matches!(module.get_string(data.name), "struct.insert" | "array.insert") {
                        let [value, s] = data.operands[..] else { return None };
                        let (value, s) = (fc.slot(value.value)?, fc.slot(s.value)?);
                        let result = fc.slot(data.results.first()?.0)?;
                        let (Ty::Agg(n), Ty::Agg(_)) = (ty[result], ty[s]) else { return None };
                        let name = match code::attr_of(ctx, module, instr.op, "field")? {
                            crate::parser::ir::attr::AttrValue::Str(id, _) => *id,
                            _ => return None,
                        };
                        let at = match ctx.get_type(module.value(data.operands[1].value).ty.base())? {
                            Type::Array { .. } => module.get_string(name).parse().ok()?,
                            Type::Aggregate { fields, .. } => fields.iter().position(|f| f.name == name)?,
                            _ => return None,
                        };
                        let &(start, count) = ranges(&aggs[n as usize]).get(at)?;
                        ops.push(Op::Copy { d: hi[result], s: hi[s], n: aggs[n as usize].leaves() as u32 });
                        origin.push((bi as u32, ii as u32));
                        let from = if matches!(ty[value], Ty::Agg(_)) { hi[value] } else { u(value) };
                        ops.push(Op::Copy { d: hi[result] + start, s: from, n: count });
                        origin.push((bi as u32, ii as u32));
                        continue;
                    }
                    let made = match Self::extra_op(unit, instr.op, &fc, &hi, &wconsts, &ty) {
                        Some(op) => op,
                        None => slow_op(&fc, module, instr, bi, ii, &mut slow)?,
                    };
                    ops.push(made);
                    origin.push((bi as u32, ii as u32));
                    continue;
                };
                let edge = |to: usize, moves: &[(usize, usize)]| -> Edge {
                    let mut flat: Vec<(u32, u32)> = Vec::new();
                    let mut boxed: Vec<(u32, u32)> = Vec::new();
                    for &(f, t) in moves.iter().filter(|(f, t)| f != t) {
                        if ty[f] == Ty::Boxed {
                            boxed.push((hi[f], hi[t]));
                            continue;
                        }
                        if let Ty::Agg(n) = ty[f] {
                            for k in 0..aggs[n as usize].leaves() as u32 {
                                flat.push((hi[f] + k, hi[t] + k));
                            }
                            continue;
                        }
                        flat.push((u(f), u(t)));
                        if hi[f] != NONE {
                            flat.push((hi[f], hi[t]));
                        }
                    }
                    let moves = flat;
                    let bmoves = boxed;
                    let parallel = !(0..moves.len()).all(|i| (i + 1..moves.len()).all(|j| moves[j].0 != moves[i].1));
                    Edge { pc: 0, block: to as u32, back: to <= bi, moves, bmoves, parallel }
                };
                match fast {
                    Fast::Const { dst, value } => ops.push(Op::Const {
                        d: u(*dst),
                        v: match value {
                            Value::Int(n) => *n,
                            Value::Float(f) => f.to_bits() as i64,
                            _ => return None,
                        },
                    }),
                    Fast::Bin { op, a, b, dst, bits } => {
                        let (d, a, b, m) = (u(*dst), u(*a), u(*b), mask(*bits));
                        ops.push(match op {
                            Bin::Add => Op::Add { d, a, b, m },
                            Bin::Sub => Op::Sub { d, a, b, m },
                            Bin::Mul => Op::Mul { d, a, b, m },
                            Bin::And => Op::And { d, a, b },
                            Bin::Or => Op::Or { d, a, b },
                            Bin::Xor => Op::Xor { d, a, b },
                        });
                    }
                    Fast::Cmp { pred, a, b, dst, bits } => ops.push(Op::Cmp { pred: *pred, d: u(*dst), a: u(*a), b: u(*b), bits: *bits }),
                    Fast::FCmp { pred, a, b, dst } => ops.push(Op::FCmp { pred: *pred, d: u(*dst), a: u(*a), b: u(*b) }),
                    Fast::Cast { signed, src, dst, from, to } => {
                        ops.push(Op::Cast { signed: *signed, d: u(*dst), s: u(*src), from: *from, to: *to })
                    }
                    Fast::Select { cond, a, b, dst } if matches!(ty[*dst], Ty::Agg(_)) => {
                        let Ty::Agg(n) = ty[*dst] else { unreachable!() };
                        for k in 0..aggs[n as usize].leaves() as u32 {
                            if k > 0 {
                                origin.push((bi as u32, ii as u32));
                            }
                            ops.push(Op::Select { d: hi[*dst] + k, c: u(*cond), a: hi[*a] + k, b: hi[*b] + k });
                        }
                    }
                    Fast::Select { cond, a, b, dst } if ty[*dst] == Ty::Boxed => {
                        ops.push(Op::BSelect { d: hi[*dst], c: u(*cond), a: hi[*a], b: hi[*b] });
                    }
                    Fast::Select { cond, a, b, dst } => {
                        ops.push(Op::Select { d: u(*dst), c: u(*cond), a: u(*a), b: u(*b) });
                        // (a wide pair takes two selects)
                        if hi[*dst] != NONE {
                            origin.push((bi as u32, ii as u32));
                            ops.push(Op::Select { d: hi[*dst], c: u(*cond), a: hi[*a], b: hi[*b] });
                        }
                    }
                    Fast::Shift { op, a, b, dst, bits } => {
                        // a shift by the width or more is an error the first interpreter reports: only a constant that is less is run here
                        match consts.get(b).map(|c| *c as u64 & mask(*bits)).filter(|by| *by < u64::from(*bits)) {
                            Some(by) => ops.push(Op::Shift { op: *op, d: u(*dst), a: u(*a), by: by as u32, bits: *bits }),
                            // (not a constant, or one that is too big: the dialect runs it, and says what is wrong)
                            None => ops.push(slow_op(&fc, module, instr, bi, ii, &mut slow)?),
                        }
                    }
                    Fast::Div { op, a, b, dst, bits } => {
                        let fine = consts.get(b).copied().filter(|&y| {
                            y as u64 & mask(*bits) != 0 && !(matches!(op, Dv::SDiv | Dv::SRem) && sext(y, *bits) == -1)
                        });
                        match fine {
                            Some(y) => ops.push(Op::Div { op: *op, d: u(*dst), a: u(*a), y, bits: *bits }),
                            None => ops.push(slow_op(&fc, module, instr, bi, ii, &mut slow)?),
                        }
                    }
                    Fast::Float { op, a, b, dst, single } => {
                        ops.push(Op::Float { op: *op, d: u(*dst), a: u(*a), b: u(*b), single: *single })
                    }
                    Fast::Offset { base, count, step, dst } => ops.push(Op::Offset { d: u(*dst), base: u(*base), count: u(*count), step: *step }),
                    Fast::Load { addr, dst, mem } => ops.push(Op::Load { d: u(*dst), addr: u(*addr), mem: *mem }),
                    Fast::Store { value, addr, mem } => ops.push(Op::Store { v: u(*value), addr: u(*addr), mem: *mem }),
                    Fast::Br { to, moves } => {
                        patches.push((ops.len(), 0, *to));
                        ops.push(Op::Jmp(Box::new(edge(*to, moves))));
                    }
                    Fast::CondBr { cond, then, otherwise } => {
                        patches.push((ops.len(), 0, then.0));
                        patches.push((ops.len(), 1, otherwise.0));
                        ops.push(Op::JmpIf {
                            c: u(*cond),
                            then: Box::new(edge(then.0, &then.1)),
                            otherwise: Box::new(edge(otherwise.0, &otherwise.1)),
                        });
                    }
                    Fast::Ret { src } => {
                        if let Some(s) = src {
                            ret = Some(ty[*s]);
                        }
                        ops.push(Op::Ret { src: src.map_or(NONE, u), hi: src.map_or(NONE, |s| hi[s]) });
                    }
                    Fast::Call { callee, args, result, .. } => {
                        // the callee must qualify (a call of the function itself does if the rest does)
                        let callable = self.inner.functions.get(&**callee).map(|c| c.clone())?;
                        match &*callable {
                            Callable::Ir { id: callee_id, .. } => {
                                if *callee_id != id && !self.callee_ok(&callable) {
                                    return None;
                                }
                            }
                            // the allocator, run by the VM itself
                            Callable::Extern { direct: Some(which), .. }
                                if matches!(
                                    which,
                                    crate::vm::HeapFn::Malloc
                                        | crate::vm::HeapFn::Free
                                        | crate::vm::HeapFn::Realloc
                                        | crate::vm::HeapFn::Calloc
                                        | crate::vm::HeapFn::AlignedAlloc
                                        | crate::vm::HeapFn::PosixMemalign
                                        | crate::vm::HeapFn::Memcpy
                                ) =>
                            {
                                if args.iter().chain(result.iter()).any(|&s| hi[s] != NONE) {
                                    return None;
                                }
                                ops.push(Op::Heap { which: *which, args: args.iter().map(|&a| u(a)).collect(), ret: result.map_or(NONE, u) });
                                origin.push((bi as u32, ii as u32));
                                continue;
                            }
                            _ => return None,
                        }
                        let site = sites.len();
                        let cell = OnceLock::new();
                        let _ = cell.set(callable);
                        sites.push(Site { name: callee.clone(), callable: cell, bc: OnceLock::new() });
                        ops.push(Op::Call {
                            site: site as u32,
                            args: args.iter().map(|&a| pair(a)).collect(),
                            ret: result.map_or((NONE, NONE), |r| pair(r)),
                        });
                    }
                    Fast::Make { fields, dst } => {
                        let Ty::Agg(n) = ty[*dst] else { return None };
                        let parts = ranges(&aggs[n as usize]);
                        for (k, (&f, &(start, count))) in fields.iter().zip(&parts).enumerate() {
                            if k > 0 {
                                origin.push((bi as u32, ii as u32));
                            }
                            let s = if matches!(ty[f], Ty::Agg(_)) { hi[f] } else { u(f) };
                            ops.push(Op::Copy { d: hi[*dst] + start, s, n: count });
                        }
                        if fields.is_empty() {
                            ops.push(Op::Copy { d: 0, s: 0, n: 0 });
                        }
                    }
                    Fast::Extract { src, at, dst } => {
                        let Ty::Agg(n) = ty[*src] else { return None };
                        let &(start, count) = ranges(&aggs[n as usize]).get(*at)?;
                        let d = if matches!(ty[*dst], Ty::Agg(_)) { hi[*dst] } else { u(*dst) };
                        ops.push(Op::Copy { d, s: hi[*src] + start, n: count });
                    }
                    Fast::LoadStruct { addr, dst, fields } => {
                        ops.push(Op::LoadAgg { addr: u(*addr), d: hi[*dst], items: fields.iter().map(|&(o, m)| (o as u32, m)).collect() });
                    }
                    Fast::StoreStruct { value, addr, fields } => {
                        ops.push(Op::StoreAgg { v: hi[*value], addr: u(*addr), items: fields.iter().map(|&(o, m)| (o as u32, m)).collect() });
                    }
                }
                origin.push((bi as u32, ii as u32));
                debug_assert_eq!(ops.len(), origin.len());
            }
        }
        for (at, which, to) in patches {
            let pc = block_pc[to];
            match &mut ops[at] {
                Op::Jmp(e) => e.pc = pc,
                Op::JmpIf { then, otherwise, .. } => {
                    if which == 0 {
                        then.pc = pc
                    } else {
                        otherwise.pc = pc
                    }
                }
                _ => {}
            }
        }
        let params: Vec<Param> = fc.blocks.first()?.args.iter().map(|&s| Param { lo: u(s), hi: hi[s], ty: ty[s] }).collect();
        Some(Arc::new(Bc {
            ops,
            slots: total,
            params,
            ret,
            ty,
            hi,
            blocks: fc.blocks.len(),
            narrow: fc.slots,
            nboxed: nboxed as usize,
            slow,
            aggs,
            origin,
            sites,
            name: own_name,
            unit: unit.clone(),
            func,
            code: fc,
        }))
    }

    /// Runs `bc` with `args` if the engine may be used now; `None` when the first interpreter must (a debugger, memory checking, an argument that is not
    /// a number).
    /// The op of an integer of 65 to 128 bits or of a float of `f16` or `bf16`: what the first interpreter runs through its dialect, made as an op of the
    /// engine (`None` for anything it does not do: the function stays on the first interpreter).
    pub(super) fn extra_op(
        unit: &Arc<Unit>,
        op: OpId,
        fc: &code::FuncCode,
        hi: &[u32],
        wconsts: &std::collections::HashMap<usize, u128>,
        _ty: &[Ty],
    ) -> Option<Op> {
        use crate::parser::ir::ids::ValueId;
        let (module, ctx) = (&unit.module, &unit.ctx);
        let data = module.op(op);
        let name = module.get_string(data.name);
        let result = data.results.first().map(|&(r, _)| r);
        let slot = |v: ValueId| fc.slot(v);
        let pair = |v: ValueId| slot(v).map(|s| (s as u32, hi[s]));
        let width = |v: ValueId| match ctx.get_type(module.value(v).ty.base())? {
            Type::Integer(b) if *b <= 128 => Some(*b),
            Type::Index => Some(64),
            _ => None,
        };
        let kind_of = |v: ValueId| match ctx.get_type(module.value(v).ty.base())? {
            Type::Float(k @ (FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64)) => Some(*k),
            _ => None,
        };
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        match name {
            "arith.constant" => {
                let r = result?;
                let bits = width(r).filter(|b| *b > 64)?;
                let n = code::attr_integer(ctx, module, op, "value")?.keep_bits(bits);
                Some(Op::WConst { d: pair(r)?, v: n.to_u128_wrapping() })
            }
            "arith.addi" | "arith.subi" | "arith.muli" | "arith.andi" | "arith.ori" | "arith.xori" => {
                let r = result?;
                let bits = width(r).filter(|b| *b > 64)?;
                let [a, b] = operands[..] else { return None };
                let o = match name {
                    "arith.addi" => Bin::Add,
                    "arith.subi" => Bin::Sub,
                    "arith.muli" => Bin::Mul,
                    "arith.andi" => Bin::And,
                    "arith.ori" => Bin::Or,
                    _ => Bin::Xor,
                };
                Some(Op::WBin { op: o, d: pair(r)?, a: pair(a)?, b: pair(b)?, bits })
            }
            "arith.cmpi" => {
                let [a, b] = operands[..] else { return None };
                let bits = width(a).filter(|b| *b > 64)?;
                let pred = code::cmpi_predicate(ctx, module, op)?;
                Some(Op::WCmp { pred, d: slot(result?)? as u32, a: pair(a)?, b: pair(b)?, bits })
            }
            "arith.extsi" | "arith.extui" | "arith.trunci" | "arith.index_cast" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                let (from, to) = (width(a)?, width(r)?);
                (from > 64 || to > 64).then_some(())?;
                Some(Op::WCast { signed: name != "arith.extui" && name != "arith.trunci", d: pair(r)?, s: pair(a)?, from, to })
            }
            "arith.shli" | "arith.shrui" | "arith.shrsi" => {
                let r = result?;
                let bits = width(r).filter(|b| *b > 64)?;
                let [a, b] = operands[..] else { return None };
                let by = *wconsts.get(&slot(b)?)? & mask128(bits);
                if by >= u128::from(bits) {
                    return None;
                }
                let o = match name {
                    "arith.shli" => Sh::Left,
                    "arith.shrui" => Sh::RightLogical,
                    _ => Sh::RightArith,
                };
                Some(Op::WShift { op: o, d: pair(r)?, a: pair(a)?, by: by as u32, bits })
            }
            "arith.divsi" | "arith.divui" | "arith.remsi" | "arith.remui" => {
                let r = result?;
                let bits = width(r).filter(|b| *b > 64)?;
                let [a, b] = operands[..] else { return None };
                let y = *wconsts.get(&slot(b)?)? & mask128(bits);
                let o = match name {
                    "arith.divsi" => Dv::SDiv,
                    "arith.divui" => Dv::UDiv,
                    "arith.remsi" => Dv::SRem,
                    _ => Dv::URem,
                };
                if y == 0 || (matches!(o, Dv::SDiv | Dv::SRem) && sext128(y, bits) == -1) {
                    return None;
                }
                Some(Op::WDiv { op: o, d: pair(r)?, a: pair(a)?, y, bits })
            }
            "arith.addf" | "arith.subf" | "arith.mulf" | "arith.divf" => {
                let r = result?;
                let kind = kind_of(r)?;
                let [a, b] = operands[..] else { return None };
                let o = match name {
                    "arith.addf" => FBin::Add,
                    "arith.subf" => FBin::Sub,
                    "arith.mulf" => FBin::Mul,
                    _ => FBin::Div,
                };
                Some(Op::FloatK { op: o, d: slot(r)? as u32, a: slot(a)? as u32, b: slot(b)? as u32, kind })
            }
            "arith.extf" | "arith.truncf" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                kind_of(a)?;
                Some(Op::FRound { d: slot(r)? as u32, s: slot(a)? as u32, kind: kind_of(r)? })
            }
            "arith.sitofp" | "arith.uitofp" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                let bits = width(a).filter(|b| (1..=64).contains(b))?;
                Some(Op::IToF { signed: name == "arith.sitofp", d: slot(r)? as u32, s: slot(a)? as u32, bits, kind: kind_of(r)? })
            }
            _ => None,
        }
    }
}
