use super::*;

fn mem_bytes(mem: Mem) -> usize {
    match mem {
        Mem::Int(n) => n as usize,
        Mem::F32 => 4,
        Mem::F64 => 8,
    }
}

fn agg_extent(items: &[(u32, Mem)]) -> usize {
    items
        .iter()
        .map(|&(offset, mem)| offset as usize + mem_bytes(mem))
        .max()
        .unwrap_or(0)
}

/// An op delegated to its dialect (wide/fallible arithmetic, vector ops, unions, etc.).
fn slow_op(
    fc: &code::FuncCode,
    module: &crate::parser::ir::module::Module,
    instr: &code::Instr,
    block: usize,
    index: usize,
    slow: &mut Vec<SlowSite>,
) -> Option<ExtraOp> {
    let data = module.op(instr.op);
    let name = module.get_string(data.name);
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
                    | "llvm.intr.memcpy"
                    | "llvm.intr.memcpy.inline"
            )
            || name.starts_with("vector.")
            || name.starts_with("union.")
            || name.starts_with("dyn."))
    {
        return None;
    }
    let operands = data
        .operands
        .iter()
        .map(|u| fc.slot(u.value))
        .collect::<Option<Vec<_>>>()?;
    let results = data
        .results
        .iter()
        .map(|&(r, _)| fc.slot(r))
        .collect::<Option<Vec<_>>>()?;
    slow.push(SlowSite {
        op: instr.op,
        block: block as u32,
        index: index as u32,
        operands,
        results,
    });
    Some(ExtraOp::Slow {
        site: (slow.len() - 1) as u32,
    })
}

fn simd_kind_of(
    ctx: &crate::parser::ir::context::Context,
    ty: crate::parser::ir::ids::TypeId,
) -> Option<SimdKind> {
    use crate::parser::ir::types::VecDim;
    let Type::Vector { elem, dims } = ctx.get_type(ty.base())? else {
        return None;
    };
    let [VecDim::Fixed(n)] = dims.as_slice() else {
        return None;
    };
    let n = *n as usize;
    match (ctx.get_type(elem.base())?, n) {
        (Type::Integer(8), 16) => Some(SimdKind::I8x16),
        (Type::Integer(8), 32) => Some(SimdKind::I8x32),
        (Type::Integer(8), 64) => Some(SimdKind::I8x64),
        (Type::Integer(16), 8) => Some(SimdKind::I16x8),
        (Type::Integer(16), 16) => Some(SimdKind::I16x16),
        (Type::Integer(16), 32) => Some(SimdKind::I16x32),
        (Type::Integer(32), 4) => Some(SimdKind::I32x4),
        (Type::Integer(32), 8) => Some(SimdKind::I32x8),
        (Type::Integer(32), 16) => Some(SimdKind::I32x16),
        (Type::Integer(64), 2) => Some(SimdKind::I64x2),
        (Type::Integer(64), 4) => Some(SimdKind::I64x4),
        (Type::Integer(64), 8) => Some(SimdKind::I64x8),
        (Type::Float(FloatKind::F32), 4) => Some(SimdKind::F32x4),
        (Type::Float(FloatKind::F32), 8) => Some(SimdKind::F32x8),
        (Type::Float(FloatKind::F32), 16) => Some(SimdKind::F32x16),
        (Type::Float(FloatKind::F64), 2) => Some(SimdKind::F64x2),
        (Type::Float(FloatKind::F64), 4) => Some(SimdKind::F64x4),
        (Type::Float(FloatKind::F64), 8) => Some(SimdKind::F64x8),
        _ => None,
    }
}

fn attr_ints(
    ctx: &crate::parser::ir::context::Context,
    module: &crate::parser::ir::module::Module,
    op: OpId,
    key: &str,
) -> Option<Vec<u32>> {
    use crate::parser::ir::attr::AttrValue;
    let av = code::attr_of(ctx, module, op, key)?;
    let list = match av {
        AttrValue::DenseArray { values, .. } | AttrValue::List(values, _) => values,
        _ => return None,
    };
    list.iter()
        .map(|v| match v {
            AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| u32::try_from(n).ok()),
            _ => None,
        })
        .collect()
}

fn shape_of(
    ctx: &crate::parser::ir::context::Context,
    ty: crate::parser::ir::ids::TypeId,
) -> Option<Shape> {
    Some(match ctx.get_type(ty.base())? {
        Type::Integer(1..=64) | Type::Index | Type::Ptr => Shape::Leaf(Ty::Int),
        Type::Float(FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64) => {
            Shape::Leaf(Ty::Float)
        }
        Type::Struct { fields, layout } if !layout.contains(crate::parser::ir::types::StructLayout::PACKED) => Shape::Group(
            fields
                .iter()
                .map(|f| shape_of(ctx, f.ty))
                .collect::<Option<_>>()?,
        ),
        Type::Array { elem, len } => {
            let n = len.value()?;
            (n <= 4096).then_some(())?;
            Shape::Group((0..n).map(|_| shape_of(ctx, *elem)).collect::<Option<_>>()?)
        }
        _ => return None,
    })
}

fn ranges(shape: &Shape) -> Vec<(u32, u32)> {
    let Shape::Group(items) = shape else {
        return Vec::new();
    };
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

/// Counts reads of each SSA register slot and tracks whether any read crosses a block boundary
/// (or feeds a `Slow` dialect op), so block-local peepholes remain 100% OSR-safe.
fn analyze_uses(
    fc: &code::FuncCode,
    module: &crate::parser::ir::module::Module,
) -> (Vec<u32>, Vec<bool>) {
    let mut def_block = vec![u32::MAX; fc.slots];
    for (bi, block) in fc.blocks.iter().enumerate() {
        for &a in &block.args {
            if let Some(d) = def_block.get_mut(a) {
                *d = bi as u32;
            }
        }
        for instr in &block.instrs {
            if let Some(fast) = &instr.fast {
                let dst = match fast {
                    Fast::Const { dst, .. }
                    | Fast::Bin { dst, .. }
                    | Fast::Cmp { dst, .. }
                    | Fast::FCmp { dst, .. }
                    | Fast::Cast { dst, .. }
                    | Fast::Select { dst, .. }
                    | Fast::Shift { dst, .. }
                    | Fast::Div { dst, .. }
                    | Fast::Float { dst, .. }
                    | Fast::Offset { dst, .. }
                    | Fast::Load { dst, .. }
                    | Fast::Make { dst, .. }
                    | Fast::Extract { dst, .. }
                    | Fast::LoadStruct { dst, .. } => Some(*dst),
                    Fast::Call { result, .. } => *result,
                    Fast::Store { .. }
                    | Fast::StoreStruct { .. }
                    | Fast::Br { .. }
                    | Fast::CondBr { .. }
                    | Fast::Ret { .. } => None,
                };
                if let Some(s) = dst {
                    def_block[s] = bi as u32;
                }
            } else {
                for &(r, _) in &module.op(instr.op).results {
                    if let Some(s) = fc.slot(r) {
                        def_block[s] = bi as u32;
                    }
                }
            }
        }
    }

    let mut uses = vec![0u32; fc.slots];
    let mut escapes = vec![false; fc.slots];
    for (bi, block) in fc.blocks.iter().enumerate() {
        let mut bump = |s: usize, force_escape: bool| {
            if let Some(c) = uses.get_mut(s) {
                *c = c.saturating_add(1);
                if force_escape || def_block[s] != bi as u32 {
                    escapes[s] = true;
                }
            }
        };
        for instr in &block.instrs {
            if let Some(fast) = &instr.fast {
                match fast {
                    Fast::Const { .. } => {}
                    Fast::Bin { a, b, .. }
                    | Fast::Cmp { a, b, .. }
                    | Fast::FCmp { a, b, .. }
                    | Fast::Float { a, b, .. } => {
                        bump(*a, false);
                        bump(*b, false);
                    }
                    // Shift/Div may fall back to `ExtraOp::Slow` when the shift amount or divisor
                    // is dynamic (or zero / -1), which reads raw `fc.slot` indices directly.
                    Fast::Shift { a, b, .. } | Fast::Div { a, b, .. } => {
                        bump(*a, true);
                        bump(*b, true);
                    }
                    Fast::Cast { src, .. }
                    | Fast::Load { addr: src, .. }
                    | Fast::Extract { src, .. }
                    | Fast::LoadStruct { addr: src, .. } => bump(*src, false),
                    Fast::Store { value, addr, .. } | Fast::StoreStruct { value, addr, .. } => {
                        bump(*value, false);
                        bump(*addr, false);
                    }
                    Fast::Offset { base, count, .. } => {
                        bump(*base, false);
                        bump(*count, false);
                    }
                    Fast::Select { cond, a, b, .. } => {
                        bump(*cond, false);
                        bump(*a, false);
                        bump(*b, false);
                    }
                    Fast::Br { moves, .. } => {
                        for &(f, _) in moves {
                            bump(f, true);
                        }
                    }
                    Fast::CondBr {
                        cond,
                        then,
                        otherwise,
                    } => {
                        bump(*cond, false);
                        for &(f, _) in &then.1 {
                            bump(f, true);
                        }
                        for &(f, _) in &otherwise.1 {
                            bump(f, true);
                        }
                    }
                    Fast::Ret { src } => {
                        if let Some(s) = src {
                            bump(*s, true);
                        }
                    }
                    Fast::Call { args, .. } => {
                        for &a in args {
                            bump(a, true);
                        }
                    }
                    Fast::Make { fields, .. } => {
                        for &f in fields {
                            bump(f, false);
                        }
                    }
                }
            } else {
                let data = module.op(instr.op);
                for u in &data.operands {
                    if let Some(s) = fc.slot(u.value) {
                        bump(s, true);
                    }
                }
            }
        }
    }
    (uses, escapes)
}

fn copy_op(d: u16, s: u16, n: u32, extra: &mut Vec<ExtraOp>) -> Op {
    if n == 1 {
        Op::Copy1 { d, s }
    } else {
        let idx = extra.len() as u32;
        extra.push(ExtraOp::Copy { d, s, n: n as u16 });
        Op::Extra(idx)
    }
}

impl Vm {
    pub(super) fn build_bc(
        &self,
        unit: &Arc<Unit>,
        func: OpId,
        id: FuncId,
        fc: Arc<code::FuncCode>,
    ) -> Option<Arc<Bc>> {
        let uses_stack = fc.uses_stack;
        let module = &unit.module;
        let ctx = &unit.ctx;
        let own_name: Arc<str> = crate::vm::name_of(unit, func).into();

        let mut consts: Vec<Option<i64>> = vec![None; fc.slots];
        for b in &fc.blocks {
            for i in &b.instrs {
                if let Some(Fast::Const { dst, value }) = &i.fast {
                    match value {
                        Value::Int(n) => consts[*dst] = Some(*n),
                        Value::Float(f) => consts[*dst] = Some(f.to_bits() as i64),
                        _ => return None,
                    }
                }
            }
        }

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
                Type::Integer(129..) | Type::Float(FloatKind::F80 | FloatKind::F128) => {
                    hi[slot] = nboxed;
                    nboxed += 1;
                    Ty::Boxed
                }
                Type::Float(FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64) => {
                    Ty::Float
                }
                Type::Vector { .. } => {
                    if let Some(kind) = simd_kind_of(ctx, module.value(v).ty) {
                        hi[slot] = total as u32;
                        total += kind.words();
                        Ty::Simd(kind)
                    } else {
                        hi[slot] = nboxed;
                        nboxed += 1;
                        Ty::Boxed
                    }
                }
                Type::Struct { .. } | Type::Array { .. } => {
                    let shape = shape_of(ctx, module.value(v).ty)?;
                    hi[slot] = total as u32;
                    total += shape.leaves();
                    aggs.push(shape);
                    Ty::Agg(aggs.len() as u32 - 1)
                }
                _ => return None,
            };
        }

        // Compact `u16` slot indices cap a function at 65,534 register words.
        if total >= NONE16 as usize || nboxed as usize >= NONE16 as usize {
            return None;
        }

        let mut wconsts: FastMap<usize, u128> = FastMap::default();
        for b in &fc.blocks {
            for i in &b.instrs {
                let data = module.op(i.op);
                if i.fast.is_none() && module.get_string(data.name) == "arith.constant" {
                    if let Some(&(r, _)) = data.results.first() {
                        if let (Some(slot), Some(n)) =
                            (fc.slot(r), code::attr_integer(ctx, module, i.op, "value"))
                        {
                            if matches!(ty[slot], Ty::Wide(_)) {
                                wconsts.insert(slot, n.to_u128_wrapping());
                            }
                        }
                    }
                }
            }
        }

        let (uses, escapes) = analyze_uses(&fc, module);

        let u16_slot = |s: usize| s as u16;
        let hi16 = |s: usize| {
            let h = hi[s];
            if h == NONE { NONE16 } else { h as u16 }
        };
        let pair16 = |s: usize| (u16_slot(s), hi16(s));

        let mut ops: Vec<Op> = Vec::new();
        let mut edges: Vec<Edge> = Vec::new();
        let mut moves_pool: Vec<(u16, u16)> = Vec::new();
        let mut bmoves_pool: Vec<(u16, u16)> = Vec::new();
        let mut calls: Vec<CallData> = Vec::new();
        let mut call_args: Vec<(u16, u16)> = Vec::new();
        let mut extra: Vec<ExtraOp> = Vec::new();
        let mut block_pc: Vec<u32> = vec![0; fc.blocks.len()];
        let mut sites: Vec<Site> = Vec::new();
        let mut edge_patches: Vec<(u32, usize)> = Vec::new();
        let mut jmp_patches: Vec<(usize, usize)> = Vec::new();
        let mut cond_patches: Vec<(usize, usize, usize)> = Vec::new();
        let mut origin: Vec<(u32, u32)> = Vec::new();
        let mut slow: Vec<SlowSite> = Vec::new();
        let mut ret: Option<Ty> = None;
        let mut local_alias: FastMap<usize, u16> = FastMap::default();

        for (bi, block) in fc.blocks.iter().enumerate() {
            block_pc[bi] = ops.len() as u32;
            local_alias.clear();
            let instrs = &block.instrs;
            let mut ii = 0;
            while ii < instrs.len() {
                let instr = &instrs[ii];
                let Some(fast) = instr.fast.as_ref() else {
                    let data = module.op(instr.op);
                    if matches!(module.get_string(data.name), "struct.insert" | "array.insert") {
                        let [value, s] = data.operands[..] else {
                            return None;
                        };
                        let (value, s) = (fc.slot(value.value)?, fc.slot(s.value)?);
                        let result = fc.slot(data.results.first()?.0)?;
                        let (Ty::Agg(n), Ty::Agg(_)) = (ty[result], ty[s]) else {
                            return None;
                        };
                        let name = match code::attr_of(ctx, module, instr.op, "field")? {
                            crate::parser::ir::attr::AttrValue::Str(id, _) => *id,
                            _ => return None,
                        };
                        let at = match ctx.get_type(module.value(data.operands[1].value).ty.base())?
                        {
                            Type::Array { .. } => module.get_string(name).parse().ok()?,
                            Type::Struct { fields, .. } => {
                                fields.iter().position(|f| f.name == name)?
                            }
                            _ => return None,
                        };
                        let &(start, count) = ranges(&aggs[n as usize]).get(at)?;
                        ops.push(copy_op(
                            hi[result] as u16,
                            hi[s] as u16,
                            aggs[n as usize].leaves() as u32,
                            &mut extra,
                        ));
                        origin.push((bi as u32, ii as u32));
                        let from = if matches!(ty[value], Ty::Agg(_)) {
                            hi[value] as u16
                        } else {
                            local_alias.get(&value).copied().unwrap_or(u16_slot(value))
                        };
                        ops.push(copy_op((hi[result] + start) as u16, from, count, &mut extra));
                        origin.push((bi as u32, ii as u32));
                        ii += 1;
                        continue;
                    }
                    let op_name = module.get_string(data.name);
                    if matches!(op_name, "arith.assume_range" | "llvm.intr.assume" | "llvm.intr.prefetch") {
                        ii += 1;
                        continue;
                    }
                    if matches!(op_name, "cf.assert" | "contract.requires" | "contract.ensures")
                        && !data.operands.is_empty()
                        && instr.dialect.is_some()
                    {
                        let cond_s = fc.slot(data.operands[0].value)?;
                        let operands = data
                            .operands
                            .iter()
                            .map(|u| fc.slot(u.value))
                            .collect::<Option<Vec<_>>>()?;
                        let site = slow.len() as u32;
                        slow.push(SlowSite {
                            op: instr.op,
                            block: bi as u32,
                            index: ii as u32,
                            operands,
                            results: Vec::new(),
                        });
                        let idx = extra.len() as u32;
                        extra.push(ExtraOp::Assert {
                            cond: local_alias.get(&cond_s).copied().unwrap_or(u16_slot(cond_s)),
                            site,
                        });
                        ops.push(Op::Extra(idx));
                        origin.push((bi as u32, ii as u32));
                        ii += 1;
                        continue;
                    }
                    if matches!(op_name, "cf.panic" | "llvm.unreachable") && instr.dialect.is_some() {
                        let operands = data
                            .operands
                            .iter()
                            .map(|u| fc.slot(u.value))
                            .collect::<Option<Vec<_>>>()?;
                        let site = slow.len() as u32;
                        slow.push(SlowSite {
                            op: instr.op,
                            block: bi as u32,
                            index: ii as u32,
                            operands,
                            results: Vec::new(),
                        });
                        let idx = extra.len() as u32;
                        extra.push(ExtraOp::Panic { site });
                        ops.push(Op::Extra(idx));
                        origin.push((bi as u32, ii as u32));
                        ii += 1;
                        continue;
                    }
                    if matches!(op_name, "ub.poison" | "llvm.mlir.zero") {
                        if let Some(&(r, _)) = data.results.first()
                            && let Some(d_slot) = fc.slot(r)
                        {
                            match ty[d_slot] {
                                Ty::Int | Ty::Float => {
                                    ops.push(Op::Const { d: u16_slot(d_slot), v: 0 });
                                    origin.push((bi as u32, ii as u32));
                                    ii += 1;
                                    continue;
                                }
                                Ty::Agg(n) => {
                                    let idx = extra.len() as u32;
                                    extra.push(ExtraOp::Zero {
                                        d: hi[d_slot] as u16,
                                        n: aggs[n as usize].leaves() as u16,
                                    });
                                    ops.push(Op::Extra(idx));
                                    origin.push((bi as u32, ii as u32));
                                    ii += 1;
                                    continue;
                                }
                                Ty::Simd(k) => {
                                    let idx = extra.len() as u32;
                                    extra.push(ExtraOp::Zero {
                                        d: hi[d_slot] as u16,
                                        n: k.words() as u16,
                                    });
                                    ops.push(Op::Extra(idx));
                                    origin.push((bi as u32, ii as u32));
                                    ii += 1;
                                    continue;
                                }
                                _ => {}
                            }
                        }
                    }
                    if op_name == "llvm.mlir.addressof" {
                        use crate::parser::ir::attr::AttrValue;
                        if let Some(&(r, _)) = data.results.first()
                            && let Some(d_slot) = fc.slot(r)
                            && let Some(av) = code::attr_of(ctx, module, instr.op, "global_name")
                        {
                            let gname = match av {
                                AttrValue::Id(id, _) => Some(module.get_ident(*id)),
                                AttrValue::Str(id, _) => Some(module.get_string(*id)),
                                AttrValue::SymbolRef(path, _) => {
                                    path.last().map(|id| module.get_ident(*id))
                                }
                                _ => None,
                            };
                            if let Some(gname) = gname
                                && let Some(dark_lang_common::runtime::Symbol::Data(id)) =
                                    self.runtime().lookup(gname)
                                // (a thread-local is at another address on each thread: looked up where it runs)
                                && !self.runtime().is_thread_local(id)
                                && let Some(addr) = self.runtime().data_address(id)
                            {
                                ops.push(Op::Const {
                                    d: u16_slot(d_slot),
                                    v: addr as i64,
                                });
                                origin.push((bi as u32, ii as u32));
                                ii += 1;
                                continue;
                            }
                        }
                    }
                    let made = match Self::extra_op(unit, instr.op, &fc, &hi, &consts, &wconsts) {
                        Some(op) => op,
                        None => slow_op(&fc, module, instr, bi, ii, &mut slow)?,
                    };
                    let idx = extra.len() as u32;
                    extra.push(made);
                    ops.push(Op::Extra(idx));
                    origin.push((bi as u32, ii as u32));
                    ii += 1;
                    continue;
                };

                let resolve = |s: usize, aliases: &FastMap<usize, u16>| -> u16 {
                    aliases.get(&s).copied().unwrap_or(s as u16)
                };

                let mut push_edge = |to: usize, moves: &[(usize, usize)], aliases: &FastMap<usize, u16>| -> u32 {
                    let moves_start = moves_pool.len() as u32;
                    let bmoves_start = bmoves_pool.len() as u32;
                    for &(f, t) in moves {
                        if ty[f] == Ty::Boxed {
                            if f != t {
                                bmoves_pool.push((hi[f] as u16, hi[t] as u16));
                            }
                            continue;
                        }
                        if let Ty::Agg(n) = ty[f] {
                            if f != t {
                                for k in 0..aggs[n as usize].leaves() as u16 {
                                    moves_pool.push((hi[f] as u16 + k, hi[t] as u16 + k));
                                }
                            }
                            continue;
                        }
                        if let Ty::Simd(k) = ty[f] {
                            if f != t {
                                for w in 0..k.words() as u16 {
                                    moves_pool.push((hi[f] as u16 + w, hi[t] as u16 + w));
                                }
                            }
                            continue;
                        }
                        let rf = resolve(f, aliases);
                        let rt = u16_slot(t);
                        if rf != rt {
                            moves_pool.push((rf, rt));
                        }
                        if hi[f] != NONE && f != t {
                            moves_pool.push((hi[f] as u16, hi[t] as u16));
                        }
                    }
                    let slice = &moves_pool[moves_start as usize..];
                    let parallel = !(0..slice.len())
                        .all(|i| (i + 1..slice.len()).all(|j| slice[j].0 != slice[i].1));
                    let edge_idx = edges.len() as u32;
                    edges.push(Edge {
                        pc: 0,
                        block: to as u32,
                        moves_start,
                        moves_len: slice.len() as u16,
                        bmoves_start,
                        bmoves_len: (bmoves_pool.len() - bmoves_start as usize) as u16,
                        back: to <= bi,
                        parallel,
                    });
                    edge_patches.push((edge_idx, to));
                    edge_idx
                };

                // Block-local identity copy elimination (`index_cast 64->64`, `muli x, 1`).
                if let Fast::Cast {
                    from: 64,
                    to: 64,
                    src,
                    dst,
                    ..
                } = fast
                {
                    if !escapes[*dst] {
                        let rsrc = resolve(*src, &local_alias);
                        local_alias.insert(*dst, rsrc);
                        ii += 1;
                        continue;
                    }
                }
                if let Fast::Bin {
                    op: Bin::Mul,
                    a,
                    b,
                    dst,
                    bits: 64,
                } = fast
                {
                    if !escapes[*dst] {
                        if consts[*b] == Some(1) {
                            let ra = resolve(*a, &local_alias);
                            local_alias.insert(*dst, ra);
                            ii += 1;
                            continue;
                        } else if consts[*a] == Some(1) {
                            let rb = resolve(*b, &local_alias);
                            local_alias.insert(*dst, rb);
                            ii += 1;
                            continue;
                        }
                    }
                }

                // Peephole 1: fuse single-use 64-bit Cmp followed immediately by CondBr on its dst.
                if let Fast::Cmp {
                    pred,
                    a,
                    b,
                    dst,
                    bits: 64,
                } = fast
                {
                    if uses[*dst] == 1 && !escapes[*dst] {
                        if let Some(Fast::CondBr {
                            cond,
                            then,
                            otherwise,
                        }) = instrs.get(ii + 1).and_then(|n| n.fast.as_ref())
                        {
                            if *cond == *dst {
                                let then_e = push_edge(then.0, &then.1, &local_alias);
                                let else_e = push_edge(otherwise.0, &otherwise.1, &local_alias);
                                let te = edges[then_e as usize];
                                let ee = edges[else_e as usize];
                                if !te.back
                                    && !ee.back
                                    && te.moves_len == 0
                                    && te.bmoves_len == 0
                                    && ee.moves_len == 0
                                    && ee.bmoves_len == 0
                                {
                                    cond_patches.push((ops.len(), then.0, otherwise.0));
                                    let ra = resolve(*a, &local_alias);
                                    let rb = resolve(*b, &local_alias);
                                    ops.push(match *pred {
                                        Pred::Eq => Op::CmpEqJmpIfFast { a: ra, b: rb, then_pc: 0, else_pc: 0 },
                                        Pred::Ne => Op::CmpNeJmpIfFast { a: ra, b: rb, then_pc: 0, else_pc: 0 },
                                        Pred::Slt => Op::CmpSltJmpIfFast { a: ra, b: rb, then_pc: 0, else_pc: 0 },
                                        Pred::Sle => Op::CmpSleJmpIfFast { a: ra, b: rb, then_pc: 0, else_pc: 0 },
                                        Pred::Sgt => Op::CmpSgtJmpIfFast { a: ra, b: rb, then_pc: 0, else_pc: 0 },
                                        Pred::Sge => Op::CmpSgeJmpIfFast { a: ra, b: rb, then_pc: 0, else_pc: 0 },
                                        other => Op::Cmp64JmpIfFast { pred: other, a: ra, b: rb, then_pc: 0, else_pc: 0 },
                                    });
                                } else {
                                    let ra = resolve(*a, &local_alias);
                                    let rb = resolve(*b, &local_alias);
                                    ops.push(match *pred {
                                        Pred::Eq => Op::CmpEqJmpIf { a: ra, b: rb, then: then_e, otherwise: else_e },
                                        Pred::Slt => Op::CmpSltJmpIf { a: ra, b: rb, then: then_e, otherwise: else_e },
                                        Pred::Sle => Op::CmpSleJmpIf { a: ra, b: rb, then: then_e, otherwise: else_e },
                                        Pred::Sge => Op::CmpSgeJmpIf { a: ra, b: rb, then: then_e, otherwise: else_e },
                                        other => Op::Cmp64JmpIf { pred: other, a: ra, b: rb, then: then_e, otherwise: else_e },
                                    });
                                }
                                origin.push((bi as u32, (ii + 1) as u32));
                                ii += 2;
                                continue;
                            }
                        }
                    }
                }

                // Peephole 2: fuse single-use GEP (`Offset` with step 1 or 8) + `Load`/`Store`.
                if let Fast::Offset {
                    base,
                    count,
                    step,
                    dst,
                } = fast
                {
                    if uses[*dst] == 1 && !escapes[*dst] {
                        if let Some(next_fast) = instrs.get(ii + 1).and_then(|n| n.fast.as_ref()) {
                            let fused = match (*step, next_fast) {
                                (1, Fast::Load { addr, dst: ld, mem: Mem::Int(1) })
                                    if *addr == *dst =>
                                {
                                    Some(Op::LoadIdx1 {
                                        d: u16_slot(*ld),
                                        base: resolve(*base, &local_alias),
                                        idx: resolve(*count, &local_alias),
                                    })
                                }
                                (
                                    8,
                                    Fast::Load {
                                        addr,
                                        dst: ld,
                                        mem: Mem::Int(8) | Mem::F64,
                                    },
                                ) if *addr == *dst => Some(Op::LoadIdx8 {
                                    d: u16_slot(*ld),
                                    base: resolve(*base, &local_alias),
                                    idx: resolve(*count, &local_alias),
                                }),
                                (
                                    1,
                                    Fast::Store {
                                        value,
                                        addr,
                                        mem: Mem::Int(1),
                                    },
                                ) if *addr == *dst => Some(Op::StoreIdx1 {
                                    v: resolve(*value, &local_alias),
                                    base: resolve(*base, &local_alias),
                                    idx: resolve(*count, &local_alias),
                                }),
                                (
                                    8,
                                    Fast::Store {
                                        value,
                                        addr,
                                        mem: Mem::Int(8) | Mem::F64,
                                    },
                                ) if *addr == *dst => Some(Op::StoreIdx8 {
                                    v: resolve(*value, &local_alias),
                                    base: resolve(*base, &local_alias),
                                    idx: resolve(*count, &local_alias),
                                }),
                                _ => None,
                            };
                            if let Some(op) = fused {
                                ops.push(op);
                                origin.push((bi as u32, (ii + 1) as u32));
                                ii += 2;
                                continue;
                            }
                        }
                    }
                }

                // Peephole 3: fuse single-use f64 `mulf` + `addf` into `FMulAdd64`.
                if let Fast::Float {
                    op: FBin::Mul,
                    a,
                    b,
                    dst,
                    single: false,
                } = fast
                {
                    if uses[*dst] == 1 && !escapes[*dst] {
                        if let Some(Fast::Float {
                            op: FBin::Add,
                            a: aa,
                            b: ab,
                            dst: d2,
                            single: false,
                        }) = instrs.get(ii + 1).and_then(|n| n.fast.as_ref())
                        {
                            let other = if *aa == *dst {
                                Some(*ab)
                            } else if *ab == *dst {
                                Some(*aa)
                            } else {
                                None
                            };
                            if let Some(c) = other {
                                ops.push(Op::FMulAdd64 {
                                    d: u16_slot(*d2),
                                    a: resolve(*a, &local_alias),
                                    b: resolve(*b, &local_alias),
                                    c: resolve(c, &local_alias),
                                });
                                origin.push((bi as u32, (ii + 1) as u32));
                                ii += 2;
                                continue;
                            }
                        }
                    }
                }

                match fast {
                    Fast::Const { dst, value } => ops.push(Op::Const {
                        d: u16_slot(*dst),
                        v: match value {
                            Value::Int(n) => *n,
                            Value::Float(f) => f.to_bits() as i64,
                            _ => return None,
                        },
                    }),
                    Fast::Bin {
                        op,
                        a,
                        b,
                        dst,
                        bits,
                    } => {
                        let (d, sa, sb) = (
                            u16_slot(*dst),
                            resolve(*a, &local_alias),
                            resolve(*b, &local_alias),
                        );
                        ops.push(match (op, *bits) {
                            (Bin::Add, 64) => {
                                if let Some(imm) = consts[*b].and_then(|c| i32::try_from(c).ok()) {
                                    Op::Add64Imm { d, a: sa, imm }
                                } else if let Some(imm) =
                                    consts[*a].and_then(|c| i32::try_from(c).ok())
                                {
                                    Op::Add64Imm { d, a: sb, imm }
                                } else {
                                    Op::Add64 { d, a: sa, b: sb }
                                }
                            }
                            (Bin::Sub, 64) => {
                                if let Some(imm) = consts[*b].and_then(|c| i32::try_from(c).ok()) {
                                    Op::Sub64Imm { d, a: sa, imm }
                                } else {
                                    Op::Sub64 { d, a: sa, b: sb }
                                }
                            }
                            (Bin::Mul, 64) => {
                                if let Some(imm) = consts[*b].and_then(|c| i32::try_from(c).ok()) {
                                    Op::Mul64Imm { d, a: sa, imm }
                                } else if let Some(imm) =
                                    consts[*a].and_then(|c| i32::try_from(c).ok())
                                {
                                    Op::Mul64Imm { d, a: sb, imm }
                                } else {
                                    Op::Mul64 { d, a: sa, b: sb }
                                }
                            }
                            (Bin::Add, b) | (Bin::Sub, b) | (Bin::Mul, b) => {
                                let idx = extra.len() as u32;
                                extra.push(ExtraOp::BinN {
                                    op: *op,
                                    d,
                                    a: sa,
                                    b: sb,
                                    bits: b,
                                });
                                Op::Extra(idx)
                            }
                            (Bin::And, _) => Op::And { d, a: sa, b: sb },
                            (Bin::Or, _) => Op::Or { d, a: sa, b: sb },
                            (Bin::Xor, _) => Op::Xor { d, a: sa, b: sb },
                        });
                    }
                    Fast::Cmp {
                        pred,
                        a,
                        b,
                        dst,
                        bits,
                    } => {
                        let (sa, sb) = (resolve(*a, &local_alias), resolve(*b, &local_alias));
                        if *bits == 64 {
                            ops.push(Op::Cmp64 {
                                pred: *pred,
                                d: u16_slot(*dst),
                                a: sa,
                                b: sb,
                            });
                        } else {
                            let idx = extra.len() as u32;
                            extra.push(ExtraOp::CmpN {
                                pred: *pred,
                                bits: *bits,
                                d: u16_slot(*dst),
                                a: sa,
                                b: sb,
                            });
                            ops.push(Op::Extra(idx));
                        }
                    }
                    Fast::FCmp { pred, a, b, dst } => {
                        let idx = extra.len() as u32;
                        extra.push(ExtraOp::FCmp {
                            pred: *pred,
                            d: u16_slot(*dst),
                            a: resolve(*a, &local_alias),
                            b: resolve(*b, &local_alias),
                        });
                        ops.push(Op::Extra(idx));
                    }
                    Fast::Cast {
                        signed,
                        src,
                        dst,
                        from,
                        to,
                    } => {
                        let rs = resolve(*src, &local_alias);
                        if *from == 64 && *to == 64 {
                            ops.push(Op::Copy1 {
                                d: u16_slot(*dst),
                                s: rs,
                            });
                        } else {
                            let idx = extra.len() as u32;
                            extra.push(ExtraOp::Cast {
                                signed: *signed,
                                from: *from,
                                to: *to,
                                d: u16_slot(*dst),
                                s: rs,
                            });
                            ops.push(Op::Extra(idx));
                        }
                    }
                    Fast::Select { cond, a, b, dst } if matches!(ty[*dst], Ty::Agg(_)) => {
                        let Ty::Agg(n) = ty[*dst] else { unreachable!() };
                        let rc = resolve(*cond, &local_alias);
                        for k in 0..aggs[n as usize].leaves() as u16 {
                            if k > 0 {
                                origin.push((bi as u32, ii as u32));
                            }
                            ops.push(Op::Select {
                                d: hi[*dst] as u16 + k,
                                c: rc,
                                a: hi[*a] as u16 + k,
                                b: hi[*b] as u16 + k,
                            });
                        }
                    }
                    Fast::Select { cond, a, b, dst } if ty[*dst] == Ty::Boxed => {
                        let idx = extra.len() as u32;
                        extra.push(ExtraOp::BSelect {
                            d: hi[*dst] as u16,
                            c: resolve(*cond, &local_alias),
                            a: hi[*a] as u16,
                            b: hi[*b] as u16,
                        });
                        ops.push(Op::Extra(idx));
                    }
                    Fast::Select { cond, a, b, dst } => {
                        let rc = resolve(*cond, &local_alias);
                        ops.push(Op::Select {
                            d: u16_slot(*dst),
                            c: rc,
                            a: resolve(*a, &local_alias),
                            b: resolve(*b, &local_alias),
                        });
                        if hi[*dst] != NONE {
                            origin.push((bi as u32, ii as u32));
                            ops.push(Op::Select {
                                d: hi[*dst] as u16,
                                c: rc,
                                a: hi[*a] as u16,
                                b: hi[*b] as u16,
                            });
                        }
                    }
                    Fast::Shift {
                        op,
                        a,
                        b,
                        dst,
                        bits,
                    } => {
                        let eop = match consts[*b]
                            .map(|c| c as u64 & mask(*bits))
                            .filter(|by| *by < u64::from(*bits))
                        {
                            Some(by) => ExtraOp::Shift {
                                op: *op,
                                d: u16_slot(*dst),
                                a: resolve(*a, &local_alias),
                                by: by as u32,
                                bits: *bits,
                            },
                            None if (1..=64).contains(bits) => ExtraOp::ShiftDyn {
                                op: *op,
                                d: u16_slot(*dst),
                                a: resolve(*a, &local_alias),
                                b: resolve(*b, &local_alias),
                                bits: *bits,
                            },
                            None => slow_op(&fc, module, instr, bi, ii, &mut slow)?,
                        };
                        let idx = extra.len() as u32;
                        extra.push(eop);
                        ops.push(Op::Extra(idx));
                    }
                    Fast::Div {
                        op,
                        a,
                        b,
                        dst,
                        bits,
                    } => {
                        let fine = consts[*b].filter(|&y| {
                            y as u64 & mask(*bits) != 0
                                && !(matches!(op, Dv::SDiv | Dv::SRem) && sext(y, *bits) == -1)
                        });
                        match fine {
                            Some(y) if *bits == 64 && y > 0 && (y as u64).is_power_of_two() => {
                                let shift = (y as u64).trailing_zeros() as u8;
                                let d = u16_slot(*dst);
                                let sa = resolve(*a, &local_alias);
                                if shift == 0 {
                                    ops.push(match op {
                                        Dv::SDiv | Dv::UDiv => Op::Copy1 { d, s: sa },
                                        Dv::SRem | Dv::URem => Op::Const { d, v: 0 },
                                    });
                                } else {
                                    ops.push(Op::DivPow2 {
                                        op: *op,
                                        d,
                                        a: sa,
                                        shift,
                                    });
                                }
                            }
                            Some(y) => {
                                let idx = extra.len() as u32;
                                extra.push(ExtraOp::Div {
                                    op: *op,
                                    d: u16_slot(*dst),
                                    a: resolve(*a, &local_alias),
                                    y,
                                    bits: *bits,
                                });
                                ops.push(Op::Extra(idx));
                            }
                            None if (1..=64).contains(bits) => {
                                let idx = extra.len() as u32;
                                extra.push(ExtraOp::DivDyn {
                                    op: *op,
                                    d: u16_slot(*dst),
                                    a: resolve(*a, &local_alias),
                                    b: resolve(*b, &local_alias),
                                    bits: *bits,
                                });
                                ops.push(Op::Extra(idx));
                            }
                            None => {
                                let idx = extra.len() as u32;
                                extra.push(slow_op(&fc, module, instr, bi, ii, &mut slow)?);
                                ops.push(Op::Extra(idx));
                            }
                        }
                    }
                    Fast::Float {
                        op,
                        a,
                        b,
                        dst,
                        single,
                    } => {
                        let (d, sa, sb) = (
                            u16_slot(*dst),
                            resolve(*a, &local_alias),
                            resolve(*b, &local_alias),
                        );
                        if *single {
                            let idx = extra.len() as u32;
                            extra.push(ExtraOp::Float32 { op: *op, d, a: sa, b: sb });
                            ops.push(Op::Extra(idx));
                        } else {
                            ops.push(match op {
                                FBin::Add => Op::FAdd64 { d, a: sa, b: sb },
                                FBin::Sub => Op::FSub64 { d, a: sa, b: sb },
                                FBin::Mul => Op::FMul64 { d, a: sa, b: sb },
                                FBin::Div => Op::FDiv64 { d, a: sa, b: sb },
                            });
                        }
                    }
                    Fast::Offset {
                        base,
                        count,
                        step,
                        dst,
                    } => {
                        let (rb, rc) = (
                            resolve(*base, &local_alias),
                            resolve(*count, &local_alias),
                        );
                        if let Ok(step32) = i32::try_from(*step) {
                            ops.push(Op::Offset {
                                d: u16_slot(*dst),
                                base: rb,
                                count: rc,
                                step: step32,
                            });
                        } else {
                            let idx = extra.len() as u32;
                            extra.push(ExtraOp::OffsetWide {
                                d: u16_slot(*dst),
                                base: rb,
                                count: rc,
                                step: *step,
                            });
                            ops.push(Op::Extra(idx));
                        }
                    }
                    Fast::Load { addr, dst, mem } => {
                        let (d, a) = (u16_slot(*dst), resolve(*addr, &local_alias));
                        ops.push(match mem {
                            Mem::Int(1) => Op::Load8 { d, addr: a },
                            Mem::Int(8) | Mem::F64 => Op::Load64 { d, addr: a },
                            _ => {
                                let idx = extra.len() as u32;
                                extra.push(ExtraOp::Load { d, addr: a, mem: *mem });
                                Op::Extra(idx)
                            }
                        });
                    }
                    Fast::Store { value, addr, mem } => {
                        let (v, a) = (resolve(*value, &local_alias), resolve(*addr, &local_alias));
                        ops.push(match mem {
                            Mem::Int(1) => Op::Store8 { v, addr: a },
                            Mem::Int(8) | Mem::F64 => Op::Store64 { v, addr: a },
                            _ => {
                                let idx = extra.len() as u32;
                                extra.push(ExtraOp::Store { v, addr: a, mem: *mem });
                                Op::Extra(idx)
                            }
                        });
                    }
                    Fast::Br { to, moves } => {
                        let e_idx = push_edge(*to, moves, &local_alias);
                        let e = edges[e_idx as usize];
                        let back_ok = !e.back || *to < NONE16 as usize;
                        let back_block = if e.back { *to as u16 } else { NONE16 };
                        if back_ok && e.bmoves_len == 0 && e.moves_len <= 2 {
                            jmp_patches.push((ops.len(), *to));
                            let ms = e.moves_start as usize;
                            match e.moves_len {
                                0 => ops.push(Op::JmpFast { pc: 0, back_block }),
                                1 => {
                                    let (f0, t0) = moves_pool[ms];
                                    ops.push(Op::Jmp1 { pc: 0, f0, t0, back_block });
                                }
                                _ => {
                                    let (f0, t0) = moves_pool[ms];
                                    let (f1, t1) = moves_pool[ms + 1];
                                    ops.push(Op::Jmp2 { pc: 0, f0, t0, f1, t1, back_block });
                                }
                            }
                        } else {
                            ops.push(Op::Jmp(e_idx));
                        }
                    }
                    Fast::CondBr {
                        cond,
                        then,
                        otherwise,
                    } => {
                        let then_e = push_edge(then.0, &then.1, &local_alias);
                        let else_e = push_edge(otherwise.0, &otherwise.1, &local_alias);
                        ops.push(Op::JmpIf {
                            c: resolve(*cond, &local_alias),
                            then: then_e,
                            otherwise: else_e,
                        });
                    }
                    Fast::Ret { src } => {
                        if let Some(s) = src {
                            ret = Some(ty[*s]);
                        }
                        ops.push(Op::Ret {
                            src: src.map_or(NONE16, |s| resolve(s, &local_alias)),
                            hi: src.map_or(NONE16, hi16),
                        });
                    }
                    Fast::Call {
                        callee,
                        args,
                        result,
                        ..
                    } => {
                        let callable = self.inner.functions.get(&**callee).map(|c| c.clone())?;
                        match &*callable {
                            Callable::Ir { id: callee_id, .. } => {
                                if *callee_id != id && !self.callee_ok(&callable) {
                                    return None;
                                }
                            }
                            Callable::FastHost { .. } | Callable::Host(_) => {}
                            Callable::Extern {
                                direct: Some(which),
                                ..
                            } if matches!(
                                which,
                                crate::vm::RuntimeFn::Malloc
                                    | crate::vm::RuntimeFn::Free
                                    | crate::vm::RuntimeFn::Realloc
                                    | crate::vm::RuntimeFn::Calloc
                                    | crate::vm::RuntimeFn::AlignedAlloc
                                    | crate::vm::RuntimeFn::PosixMemalign
                                    | crate::vm::RuntimeFn::Memcpy
                                    | crate::vm::RuntimeFn::Exit
                                    | crate::vm::RuntimeFn::Abort
                            ) =>
                            {
                                if args.iter().chain(result.iter()).any(|&s| hi[s] != NONE) {
                                    return None;
                                }
                                let idx = extra.len() as u32;
                                extra.push(ExtraOp::Runtime {
                                    which: *which,
                                    args: args.iter().map(|&a| resolve(a, &local_alias)).collect(),
                                    ret: result.map_or(NONE16, u16_slot),
                                });
                                ops.push(Op::Extra(idx));
                                origin.push((bi as u32, ii as u32));
                                ii += 1;
                                continue;
                            }
                            _ => return None,
                        }
                        let site = sites.len() as u32;
                        sites.push(Site {
                            name: callee.clone(),
                            callable,
                            bc: OnceLock::new(),
                        });
                        let args_start = call_args.len() as u32;
                        call_args.extend(
                            args.iter()
                                .map(|&a| (resolve(a, &local_alias), hi16(a))),
                        );
                        let (ret_lo, ret_hi) = result.map_or((NONE16, NONE16), pair16);
                        let call_idx = calls.len() as u32;
                        calls.push(CallData {
                            site,
                            args_start,
                            args_len: args.len() as u16,
                            ret_lo,
                            ret_hi,
                        });
                        ops.push(Op::Call(call_idx));
                    }
                    Fast::Make { fields, dst } => {
                        let Ty::Agg(n) = ty[*dst] else { return None };
                        let parts = ranges(&aggs[n as usize]);
                        for (k, (&f, &(start, count))) in fields.iter().zip(&parts).enumerate() {
                            if k > 0 {
                                origin.push((bi as u32, ii as u32));
                            }
                            let s = if matches!(ty[f], Ty::Agg(_)) {
                                hi[f] as u16
                            } else {
                                resolve(f, &local_alias)
                            };
                            ops.push(copy_op((hi[*dst] + start) as u16, s, count, &mut extra));
                        }
                        if fields.is_empty() {
                            ops.push(copy_op(0, 0, 0, &mut extra));
                        }
                    }
                    Fast::Extract { src, at, dst } => {
                        let Ty::Agg(n) = ty[*src] else { return None };
                        let &(start, count) = ranges(&aggs[n as usize]).get(*at)?;
                        let d = if matches!(ty[*dst], Ty::Agg(_)) {
                            hi[*dst] as u16
                        } else {
                            u16_slot(*dst)
                        };
                        ops.push(copy_op(d, (hi[*src] + start) as u16, count, &mut extra));
                    }
                    Fast::LoadStruct { addr, dst, fields } => {
                        let ra = resolve(*addr, &local_alias);
                        if let [(0, Mem::Int(8) | Mem::F64), (off1, Mem::Int(8) | Mem::F64)] =
                            fields[..]
                        {
                            if let Ok(off1) = u16::try_from(off1) {
                                ops.push(Op::LoadAgg2 {
                                    d: hi[*dst] as u16,
                                    addr: ra,
                                    off1,
                                });
                                origin.push((bi as u32, ii as u32));
                                ii += 1;
                                continue;
                            }
                        }
                        let items: Box<[(u32, Mem)]> =
                            fields.iter().map(|&(o, m)| (o as u32, m)).collect();
                        let ext = agg_extent(&items);
                        let idx = extra.len() as u32;
                        extra.push(ExtraOp::LoadAgg {
                            addr: ra,
                            d: hi[*dst] as u16,
                            items,
                            extent: ext,
                        });
                        ops.push(Op::Extra(idx));
                    }
                    Fast::StoreStruct {
                        value,
                        addr,
                        fields,
                    } => {
                        let ra = resolve(*addr, &local_alias);
                        if let [(0, Mem::Int(8) | Mem::F64), (off1, Mem::Int(8) | Mem::F64)] =
                            fields[..]
                        {
                            if let Ok(off1) = u16::try_from(off1) {
                                ops.push(Op::StoreAgg2 {
                                    v: hi[*value] as u16,
                                    addr: ra,
                                    off1,
                                });
                                origin.push((bi as u32, ii as u32));
                                ii += 1;
                                continue;
                            }
                        }
                        let items: Box<[(u32, Mem)]> =
                            fields.iter().map(|&(o, m)| (o as u32, m)).collect();
                        let ext = agg_extent(&items);
                        let idx = extra.len() as u32;
                        extra.push(ExtraOp::StoreAgg {
                            v: hi[*value] as u16,
                            addr: ra,
                            items,
                            extent: ext,
                        });
                        ops.push(Op::Extra(idx));
                    }
                }
                origin.push((bi as u32, ii as u32));
                debug_assert_eq!(ops.len(), origin.len());
                ii += 1;
            }
        }

        for (edge_idx, to) in edge_patches {
            edges[edge_idx as usize].pc = block_pc[to];
        }
        for (op_idx, to) in jmp_patches {
            match &mut ops[op_idx] {
                Op::JmpFast { pc, .. } | Op::Jmp1 { pc, .. } | Op::Jmp2 { pc, .. } => {
                    *pc = block_pc[to];
                }
                _ => {}
            }
        }
        for (op_idx, then_b, else_b) in cond_patches {
            match &mut ops[op_idx] {
                Op::Cmp64JmpIfFast { then_pc, else_pc, .. }
                | Op::CmpEqJmpIfFast { then_pc, else_pc, .. }
                | Op::CmpNeJmpIfFast { then_pc, else_pc, .. }
                | Op::CmpSltJmpIfFast { then_pc, else_pc, .. }
                | Op::CmpSleJmpIfFast { then_pc, else_pc, .. }
                | Op::CmpSgtJmpIfFast { then_pc, else_pc, .. }
                | Op::CmpSgeJmpIfFast { then_pc, else_pc, .. } => {
                    *then_pc = block_pc[then_b];
                    *else_pc = block_pc[else_b];
                }
                _ => {}
            }
        }

        let params: Vec<Param> = fc
            .blocks
            .first()?
            .args
            .iter()
            .map(|&s| Param {
                lo: u16_slot(s),
                hi: hi16(s),
                ty: ty[s],
            })
            .collect();
        let all_scalar_params = params
            .iter()
            .all(|p| matches!(p.ty, Ty::Int | Ty::Float));
        let scalar_ret = matches!(ret, Some(Ty::Int | Ty::Float));

        Some(Arc::new(Bc {
            ops,
            edges,
            moves: moves_pool,
            bmoves: bmoves_pool,
            calls,
            call_args,
            extra,
            slots: total,
            params,
            all_scalar_params,
            scalar_ret,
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
            uses_stack,
            #[cfg(not(debug_assertions))]
            direct: OnceLock::new(),
            #[cfg(all(
                not(debug_assertions),
                unix,
                any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "riscv64")
            ))]
            jit: OnceLock::new(),
            #[cfg(all(
                not(debug_assertions),
                unix,
                any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "riscv64")
            ))]
            jit_uses_heap: Default::default(),
            #[cfg(all(
                not(debug_assertions),
                unix,
                any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "riscv64")
            ))]
            jit_effects: Default::default(),
        }))
    }

    /// Lowers wide (`i65..=i128`), `f16`/`bf16`, and stack `llvm.alloca` operations into [`ExtraOp`].
    fn extra_op(
        unit: &Arc<Unit>,
        op: OpId,
        fc: &code::FuncCode,
        hi: &[u32],
        consts: &[Option<i64>],
        wconsts: &FastMap<usize, u128>,
    ) -> Option<ExtraOp> {
        use crate::parser::ir::ids::ValueId;
        let (module, ctx) = (&unit.module, &unit.ctx);
        let data = module.op(op);
        let name = module.get_string(data.name);
        let result = data.results.first().map(|&(r, _)| r);
        let slot = |v: ValueId| fc.slot(v);
        let hi16 = |s: usize| {
            let h = hi[s];
            if h == NONE { NONE16 } else { h as u16 }
        };
        let pair = |v: ValueId| slot(v).map(|s| (s as u16, hi16(s)));
        let width = |v: ValueId| match ctx.get_type(module.value(v).ty.base())? {
            Type::Integer(b) if *b <= 128 => Some(*b),
            Type::Index => Some(64),
            _ => None,
        };
        let kind_of = |v: ValueId| match ctx.get_type(module.value(v).ty.base())? {
            Type::Float(k @ (FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64)) => {
                Some(*k)
            }
            _ => None,
        };
        let simd_kind = |v: ValueId| simd_kind_of(ctx, module.value(v).ty);
        let simd_base = |v: ValueId| slot(v).map(|s| hi16(s)).filter(|&h| h != NONE16);
        let operands: SmallVec<[ValueId; 4]> = data.operands.iter().map(|u| u.value).collect();
        // Unboxed 128/256/512-bit SIMD ops.
        match name {
            "llvm.load" => {
                if let Some(r) = result
                    && let Some(kind) = simd_kind(r)
                    && let [addr] = operands[..]
                {
                    return Some(ExtraOp::SimdLoad {
                        kind,
                        d: simd_base(r)?,
                        addr: slot(addr)? as u16,
                    });
                }
            }
            "llvm.store" => {
                if let [val, addr] = operands[..]
                    && let Some(kind) = simd_kind(val)
                {
                    return Some(ExtraOp::SimdStore {
                        kind,
                        v: simd_base(val)?,
                        addr: slot(addr)? as u16,
                    });
                }
            }
            "vector.splat" | "vector.broadcast" => {
                if let Some(r) = result
                    && let Some(kind) = simd_kind(r)
                    && let [scalar] = operands[..]
                    && simd_kind(scalar).is_none()
                {
                    return Some(ExtraOp::SimdSplat {
                        kind,
                        d: simd_base(r)?,
                        scalar: slot(scalar)? as u16,
                    });
                }
            }
            "arith.addi" | "arith.subi" | "arith.muli" | "arith.andi" | "arith.ori"
            | "arith.xori" | "arith.shli" | "arith.shrui" | "arith.shrsi"
            | "arith.addf" | "arith.subf" | "arith.mulf" | "arith.divf" => {
                if let Some(r) = result
                    && let Some(kind) = simd_kind(r)
                    && let [a, b] = operands[..]
                {
                    let sop = match name {
                        "arith.addi" | "arith.addf" => SimdBinOp::Add,
                        "arith.subi" | "arith.subf" => SimdBinOp::Sub,
                        "arith.muli" | "arith.mulf" => SimdBinOp::Mul,
                        "arith.divf" => SimdBinOp::Div,
                        "arith.andi" => SimdBinOp::And,
                        "arith.ori" => SimdBinOp::Or,
                        "arith.xori" => SimdBinOp::Xor,
                        "arith.shli" => SimdBinOp::Shl,
                        "arith.shrui" => SimdBinOp::LShr,
                        _ => SimdBinOp::AShr,
                    };
                    return Some(ExtraOp::SimdBin {
                        kind,
                        op: sop,
                        d: simd_base(r)?,
                        a: simd_base(a)?,
                        b: simd_base(b)?,
                    });
                }
            }
            "vector.fma" | "math.fma" => {
                if let Some(r) = result
                    && let Some(kind) = simd_kind(r).filter(|k| k.is_float())
                    && let [a, b, c] = operands[..]
                {
                    return Some(ExtraOp::SimdFma {
                        kind,
                        d: simd_base(r)?,
                        a: simd_base(a)?,
                        b: simd_base(b)?,
                        c: simd_base(c)?,
                    });
                }
            }
            "vector.reduction" => {
                use crate::parser::ir::attr::AttrValue;
                if let Some(r) = result
                    && let [src] = operands[..]
                    && let Some(kind) = simd_kind(src)
                    && let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs)
                {
                    let kind_key = module.attr_key("kind");
                    let is_add = items.iter().any(|(k, v)| {
                        *k == kind_key
                            && match ctx.get_attr(*v) {
                                Some(AttrValue::Id(id, _)) => module.get_ident(*id) == "add",
                                Some(AttrValue::Str(s, _)) => module.get_string(*s) == "add",
                                _ => false,
                            }
                    });
                    if is_add {
                        return Some(ExtraOp::SimdReduceAdd {
                            kind,
                            d: slot(r)? as u16,
                            src: simd_base(src)?,
                        });
                    }
                }
            }
            "vector.extractelement" => {
                if let Some(r) = result
                    && let [src, idx] = operands[..]
                    && let Some(kind) = simd_kind(src)
                {
                    let idx_s = slot(idx)?;
                    if let Some(Some(c)) = consts.get(idx_s)
                        && *c >= 0
                        && (*c as usize) < kind.lanes()
                    {
                        return Some(ExtraOp::SimdExtractConst {
                            kind,
                            d: slot(r)? as u16,
                            src: simd_base(src)?,
                            lane: *c as u16,
                        });
                    }
                    return Some(ExtraOp::SimdExtractDyn {
                        kind,
                        d: slot(r)? as u16,
                        src: simd_base(src)?,
                        idx: idx_s as u16,
                    });
                }
            }
            "vector.insertelement" => {
                if let Some(r) = result
                    && let [val, src, idx] = operands[..]
                    && let Some(kind) = simd_kind(r)
                {
                    let idx_s = slot(idx)?;
                    if let Some(Some(c)) = consts.get(idx_s)
                        && *c >= 0
                        && (*c as usize) < kind.lanes()
                    {
                        return Some(ExtraOp::SimdInsertConst {
                            kind,
                            d: simd_base(r)?,
                            src: simd_base(src)?,
                            val: slot(val)? as u16,
                            lane: *c as u16,
                        });
                    }
                    return Some(ExtraOp::SimdInsertDyn {
                        kind,
                        d: simd_base(r)?,
                        src: simd_base(src)?,
                        val: slot(val)? as u16,
                        idx: idx_s as u16,
                    });
                }
            }
            "vector.extract" => {
                if let Some(r) = result
                    && let [src] = operands[..]
                    && let Some(kind) = simd_kind(src)
                    && let Some(pos) = attr_ints(ctx, module, op, "position")
                    && pos.len() == 1
                    && (pos[0] as usize) < kind.lanes()
                {
                    return Some(ExtraOp::SimdExtractConst {
                        kind,
                        d: slot(r)? as u16,
                        src: simd_base(src)?,
                        lane: pos[0] as u16,
                    });
                }
            }
            "vector.insert" => {
                if let Some(r) = result
                    && let [val, src] = operands[..]
                    && let Some(kind) = simd_kind(r)
                    && let Some(pos) = attr_ints(ctx, module, op, "position")
                    && pos.len() == 1
                    && (pos[0] as usize) < kind.lanes()
                {
                    return Some(ExtraOp::SimdInsertConst {
                        kind,
                        d: simd_base(r)?,
                        src: simd_base(src)?,
                        val: slot(val)? as u16,
                        lane: pos[0] as u16,
                    });
                }
            }
            "vector.shuffle" => {
                if let Some(r) = result
                    && let [a, b] = operands[..]
                    && let Some(dst_kind) = simd_kind(r)
                    && let Some(src_kind) = simd_kind(a)
                    && simd_kind(b) == Some(src_kind)
                    && dst_kind.elem_bytes() == src_kind.elem_bytes()
                    && let Some(mask) = attr_ints(ctx, module, op, "mask")
                    && mask.len() == dst_kind.lanes()
                {
                    return Some(ExtraOp::SimdShuffle {
                        dst_kind,
                        src_kind,
                        d: simd_base(r)?,
                        a: simd_base(a)?,
                        b: simd_base(b)?,
                        mask: mask.into_boxed_slice(),
                    });
                }
            }
            "vector.bitcast" | "vector.shape_cast" => {
                if let Some(r) = result
                    && let [src] = operands[..]
                    && let Some(dk) = simd_kind(r)
                    && let Some(sk) = simd_kind(src)
                    && dk.bytes() == sk.bytes()
                {
                    return Some(ExtraOp::Copy {
                        d: simd_base(r)?,
                        s: simd_base(src)?,
                        n: dk.words() as u16,
                    });
                }
            }
            _ => {}
        }
        // Scalar lowest-common-denominator post-VM_LOWER ops (arith, llvm, math, builtin)
        match name {
            "arith.negf" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                if matches!(kind_of(r)?, FloatKind::F32 | FloatKind::F64) {
                    return Some(ExtraOp::FNeg {
                        d: slot(r)? as u16,
                        s: slot(a)? as u16,
                    });
                }
            }
            "arith.minsi" | "arith.maxsi" | "arith.minui" | "arith.maxui" => {
                let r = result?;
                let [a, b] = operands[..] else { return None };
                let bits = width(r).filter(|b| (1..=64).contains(b))?;
                let pred = match name {
                    "arith.minsi" => Pred::Slt,
                    "arith.maxsi" => Pred::Sgt,
                    "arith.minui" => Pred::Ult,
                    _ => Pred::Ugt,
                };
                return Some(ExtraOp::IntMinMax {
                    pred,
                    d: slot(r)? as u16,
                    a: slot(a)? as u16,
                    b: slot(b)? as u16,
                    bits,
                });
            }
            "arith.bitcast" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                if let (Some(dk), Some(sk)) = (simd_kind(r), simd_kind(a))
                    && dk.bytes() == sk.bytes()
                {
                    return Some(ExtraOp::Copy {
                        d: simd_base(r)?,
                        s: simd_base(a)?,
                        n: dk.words() as u16,
                    });
                }
                let from_f = kind_of(a);
                let to_f = kind_of(r);
                let from_i = width(a);
                let to_i = width(r);
                let valid = matches!(
                    (from_f, to_f, from_i, to_i),
                    (Some(FloatKind::F32), None, _, Some(32))
                        | (None, Some(FloatKind::F32), Some(32), _)
                        | (Some(FloatKind::F64), None, _, Some(64))
                        | (None, Some(FloatKind::F64), Some(64), _)
                        | (Some(FloatKind::F32), Some(FloatKind::F32), _, _)
                        | (Some(FloatKind::F64), Some(FloatKind::F64), _, _)
                );
                if valid {
                    return Some(ExtraOp::Bitcast {
                        d: slot(r)? as u16,
                        s: slot(a)? as u16,
                        from_f32: from_f == Some(FloatKind::F32),
                        to_f32: to_f == Some(FloatKind::F32),
                    });
                }
            }
            "llvm.ptrtoint" | "llvm.inttoptr" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                let from = match ctx.get_type(module.value(a).ty.base())? {
                    Type::Ptr | Type::Index => 64,
                    Type::Integer(b) if *b <= 64 => *b,
                    _ => return None,
                };
                let to = match ctx.get_type(module.value(r).ty.base())? {
                    Type::Ptr | Type::Index => 64,
                    Type::Integer(b) if *b <= 64 => *b,
                    _ => return None,
                };
                return Some(ExtraOp::Cast {
                    signed: false,
                    from,
                    to,
                    d: slot(r)? as u16,
                    s: slot(a)? as u16,
                });
            }
            "llvm.intr.memcpy" | "llvm.intr.memcpy.inline" | "llvm.intr.memmove"
            | "llvm.intr.memset" => {
                if operands.len() >= 3 {
                    let kind = match name {
                        "llvm.intr.memmove" => MemOpKind::Memmove,
                        "llvm.intr.memset" => MemOpKind::Memset,
                        _ => MemOpKind::Memcpy,
                    };
                    return Some(ExtraOp::MemOp {
                        kind,
                        dst: slot(operands[0])? as u16,
                        src_or_val: slot(operands[1])? as u16,
                        len: slot(operands[2])? as u16,
                    });
                }
            }
            "math.absf" | "math.sqrt" | "math.floor" | "math.ceil" | "math.round"
            | "math.roundeven" | "math.trunc" | "math.sin" | "math.cos" | "math.tan"
            | "math.asin" | "math.acos" | "math.atan" | "math.sinh" | "math.cosh"
            | "math.tanh" | "math.asinh" | "math.acosh" | "math.atanh" | "math.exp"
            | "math.exp2" | "math.expm1" | "math.log" | "math.log2" | "math.log10"
            | "math.log1p" | "math.cbrt" | "math.rsqrt" | "math.isfinite" | "math.isinf"
            | "math.isnan" | "math.isnormal" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                let k = kind_of(a)?;
                if matches!(k, FloatKind::F32 | FloatKind::F64) {
                    let mop = match name {
                        "math.absf" => MathUnaryOp::Abs,
                        "math.sqrt" => MathUnaryOp::Sqrt,
                        "math.floor" => MathUnaryOp::Floor,
                        "math.ceil" => MathUnaryOp::Ceil,
                        "math.round" => MathUnaryOp::Round,
                        "math.roundeven" => MathUnaryOp::RoundEven,
                        "math.trunc" => MathUnaryOp::Trunc,
                        "math.sin" => MathUnaryOp::Sin,
                        "math.cos" => MathUnaryOp::Cos,
                        "math.tan" => MathUnaryOp::Tan,
                        "math.asin" => MathUnaryOp::Asin,
                        "math.acos" => MathUnaryOp::Acos,
                        "math.atan" => MathUnaryOp::Atan,
                        "math.sinh" => MathUnaryOp::Sinh,
                        "math.cosh" => MathUnaryOp::Cosh,
                        "math.tanh" => MathUnaryOp::Tanh,
                        "math.asinh" => MathUnaryOp::Asinh,
                        "math.acosh" => MathUnaryOp::Acosh,
                        "math.atanh" => MathUnaryOp::Atanh,
                        "math.exp" => MathUnaryOp::Exp,
                        "math.exp2" => MathUnaryOp::Exp2,
                        "math.expm1" => MathUnaryOp::ExpM1,
                        "math.log" => MathUnaryOp::Log,
                        "math.log2" => MathUnaryOp::Log2,
                        "math.log10" => MathUnaryOp::Log10,
                        "math.log1p" => MathUnaryOp::Log1p,
                        "math.cbrt" => MathUnaryOp::Cbrt,
                        "math.rsqrt" => MathUnaryOp::Rsqrt,
                        "math.isfinite" => MathUnaryOp::IsFinite,
                        "math.isinf" => MathUnaryOp::IsInf,
                        "math.isnan" => MathUnaryOp::IsNaN,
                        _ => MathUnaryOp::IsNormal,
                    };
                    return Some(ExtraOp::MathUnary {
                        op: mop,
                        d: slot(r)? as u16,
                        s: slot(a)? as u16,
                        is_f32: k == FloatKind::F32,
                    });
                }
            }
            "math.atan2" | "math.copysign" | "math.powf" | "arith.remf"
            | "arith.maximumf" | "arith.minimumf" | "arith.maxnumf" | "arith.minnumf" => {
                let r = result?;
                let [a, b] = operands[..] else { return None };
                let k = kind_of(r)?;
                if matches!(k, FloatKind::F32 | FloatKind::F64) {
                    let mop = match name {
                        "math.atan2" => MathBinaryOp::Atan2,
                        "math.copysign" => MathBinaryOp::CopySign,
                        "math.powf" => MathBinaryOp::Powf,
                        "arith.remf" => MathBinaryOp::Remf,
                        "arith.maximumf" => MathBinaryOp::Maximumf,
                        "arith.minimumf" => MathBinaryOp::Minimumf,
                        "arith.maxnumf" => MathBinaryOp::MaxNumf,
                        _ => MathBinaryOp::MinNumf,
                    };
                    return Some(ExtraOp::MathBinary {
                        op: mop,
                        d: slot(r)? as u16,
                        a: slot(a)? as u16,
                        b: slot(b)? as u16,
                        is_f32: k == FloatKind::F32,
                    });
                }
            }
            "math.absi" | "math.ctlz" | "math.cttz" | "math.ctpop" | "math.bswap" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                let bits = width(r).filter(|b| (1..=64).contains(b))?;
                let mop = match name {
                    "math.absi" => MathIntOp::Absi,
                    "math.ctlz" => MathIntOp::Ctlz,
                    "math.cttz" => MathIntOp::Cttz,
                    "math.ctpop" => MathIntOp::Ctpop,
                    _ => MathIntOp::Bswap,
                };
                return Some(ExtraOp::MathInt {
                    op: mop,
                    d: slot(r)? as u16,
                    s: slot(a)? as u16,
                    bits,
                });
            }
            _ => {}
        }
        match name {
            "arith.addui_extended" => {
                let [a, b] = operands[..] else { return None };
                let bits = width(a).filter(|b| (1..=64).contains(b))?;
                if data.results.len() != 2 {
                    return None;
                }
                let d_val = slot(data.results[0].0)? as u16;
                let d_ovf = slot(data.results[1].0)? as u16;
                Some(ExtraOp::AddUiExt {
                    d_val,
                    d_ovf,
                    a: slot(a)? as u16,
                    b: slot(b)? as u16,
                    bits,
                })
            }
            "arith.mulsi_extended" => {
                let [a, b] = operands[..] else { return None };
                let bits = width(a).filter(|b| (1..=64).contains(b))?;
                if data.results.len() != 2 {
                    return None;
                }
                let d_lo = slot(data.results[0].0)? as u16;
                let d_hi = slot(data.results[1].0)? as u16;
                Some(ExtraOp::MulSiExt {
                    d_lo,
                    d_hi,
                    a: slot(a)? as u16,
                    b: slot(b)? as u16,
                    bits,
                })
            }
            "arith.mului_extended" => {
                let [a, b] = operands[..] else { return None };
                let bits = width(a).filter(|b| (1..=64).contains(b))?;
                if data.results.len() != 2 {
                    return None;
                }
                let d_lo = slot(data.results[0].0)? as u16;
                let d_hi = slot(data.results[1].0)? as u16;
                Some(ExtraOp::MulUiExt {
                    d_lo,
                    d_hi,
                    a: slot(a)? as u16,
                    b: slot(b)? as u16,
                    bits,
                })
            }
            "arith.constant" => {
                let r = result?;
                let bits = width(r).filter(|b| *b > 64)?;
                let n = code::attr_integer(ctx, module, op, "value")?.keep_bits(bits);
                Some(ExtraOp::WConst {
                    d: pair(r)?,
                    v: n.to_u128_wrapping(),
                })
            }
            "arith.addi" | "arith.subi" | "arith.muli" | "arith.andi" | "arith.ori"
            | "arith.xori" => {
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
                Some(ExtraOp::WBin {
                    op: o,
                    d: pair(r)?,
                    a: pair(a)?,
                    b: pair(b)?,
                    bits,
                })
            }
            "arith.cmpi" => {
                let [a, b] = operands[..] else { return None };
                let bits = width(a).filter(|b| *b > 64)?;
                let pred = code::cmpi_predicate(ctx, module, op)?;
                Some(ExtraOp::WCmp {
                    pred,
                    d: slot(result?)? as u16,
                    a: pair(a)?,
                    b: pair(b)?,
                    bits,
                })
            }
            "arith.extsi" | "arith.extui" | "arith.trunci" | "arith.index_cast" | "arith.index_castui" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                let (from, to) = (width(a)?, width(r)?);
                (from > 64 || to > 64).then_some(())?;
                Some(ExtraOp::WCast {
                    signed: matches!(name, "arith.extsi" | "arith.index_cast"),
                    d: pair(r)?,
                    s: pair(a)?,
                    from,
                    to,
                })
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
                Some(ExtraOp::WShift {
                    op: o,
                    d: pair(r)?,
                    a: pair(a)?,
                    by: by as u32,
                    bits,
                })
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
                Some(ExtraOp::WDiv {
                    op: o,
                    d: pair(r)?,
                    a: pair(a)?,
                    y,
                    bits,
                })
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
                Some(ExtraOp::FloatK {
                    op: o,
                    d: slot(r)? as u16,
                    a: slot(a)? as u16,
                    b: slot(b)? as u16,
                    kind,
                })
            }
            "arith.extf" | "arith.truncf" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                kind_of(a)?;
                Some(ExtraOp::FRound {
                    d: slot(r)? as u16,
                    s: slot(a)? as u16,
                    kind: kind_of(r)?,
                })
            }
            "arith.sitofp" | "arith.uitofp" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                let bits = width(a).filter(|b| (1..=64).contains(b))?;
                Some(ExtraOp::IToF {
                    signed: name == "arith.sitofp",
                    d: slot(r)? as u16,
                    s: slot(a)? as u16,
                    bits,
                    kind: kind_of(r)?,
                })
            }
            "arith.fptosi" | "arith.fptoui" => {
                let r = result?;
                let [a] = operands[..] else { return None };
                let bits = width(r).filter(|b| (1..=64).contains(b))?;
                let k = kind_of(a)?;
                if !matches!(k, FloatKind::F32 | FloatKind::F64) {
                    return None;
                }
                Some(ExtraOp::FToI {
                    signed: name == "arith.fptosi",
                    d: slot(r)? as u16,
                    s: slot(a)? as u16,
                    bits,
                })
            }
            "llvm.alloca" => {
                use crate::parser::ir::attr::AttrValue;
                let r = result?;
                let [count_v] = operands[..] else { return None };
                let count_s = slot(count_v)?;
                let elem_key = module.attr_key("elem_type");
                let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else {
                    return None;
                };
                let (_, av) = items.iter().find(|(k, _)| *k == elem_key)?;
                let AttrValue::Type(elem, _) = ctx.get_attr(*av)? else {
                    return None;
                };
                let each = crate::vm::memory::size_of(module, ctx, *elem).ok()?;
                let each_u32 = u32::try_from(each).ok()?;
                let d = slot(r)? as u16;
                if let Some(Some(n)) = consts.get(count_s)
                    && *n >= 0
                    && let Some(bytes) = (*n as u64).checked_mul(u64::from(each_u32))
                    && let Ok(bytes_u32) = u32::try_from(bytes)
                {
                    Some(ExtraOp::AllocaConst { d, bytes: bytes_u32 })
                } else {
                    Some(ExtraOp::Alloca {
                        d,
                        count: count_s as u16,
                        each: each_u32,
                    })
                }
            }
            _ => None,
        }
    }
}
