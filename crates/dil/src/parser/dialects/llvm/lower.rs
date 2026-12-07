//! The ops of MLIR's `llvm` dialect that have a meaning in the VM, as the dialects the VM has: arithmetic, comparisons, conversions, `select` and constants as `arith`; vector element ops
//! as `vector`; (the memory ops are not lowered: the VM runs them, see `memory.rs`); `br`, `cond_br` and `return` as `cf` and `func`; `call` as `func.call`;
//! and the intrinsics that are math (`llvm.intr.sqrt`, `fma`, `ctlz`, `smax`, …), `memcpy`/`memset`, the integer vector reductions and `assume`/`expect`/`lifetime`. The JIT does not use any
//! of this: the ops cross to MLIR as they are. They are written in the generic form (`"llvm.add"(%a, %b) : (i32, i32) -> i32`), which is MLIR's own, or for the arithmetic, the conversions and the saturating and overflow intrinsics in the custom syntax of `syntax.rs` (`llvm.add %a, %b : i32`); the attributes that are
//! properties there (`overflowFlags`, `fastmathFlags`, `predicate`, `elem_type`, `rawConstantIndices`) are read as they are written.
//!
//! Not here: `llvm.func` (it is read as a `func.func`, see `mod.rs`) and `llvm.mlir.global` (a memory op, see `memory.rs`), `switch`, `invoke`/`landingpad`/`resume`, `indirectbr`, `va_arg`, `blockaddress`, aliases and
//! metadata, calls through a pointer, and the intrinsics that name an instruction or a debug record.

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::Type,
    },
    rewrite::{OpSpec, PatternSet, Rewriter},
};

type Rw<'a, 'b> = Rewriter<'a, 'b>;

/// `llvm` op, `arith` op for integers, `arith` op for floats (`""` for none).
const ARITH: &[(&str, &str)] = &[
    ("llvm.add", "arith.addi"),
    ("llvm.sub", "arith.subi"),
    ("llvm.mul", "arith.muli"),
    ("llvm.sdiv", "arith.divsi"),
    ("llvm.udiv", "arith.divui"),
    ("llvm.srem", "arith.remsi"),
    ("llvm.urem", "arith.remui"),
    ("llvm.and", "arith.andi"),
    ("llvm.or", "arith.ori"),
    ("llvm.xor", "arith.xori"),
    ("llvm.shl", "arith.shli"),
    ("llvm.lshr", "arith.shrui"),
    ("llvm.ashr", "arith.shrsi"),
    ("llvm.fadd", "arith.addf"),
    ("llvm.fsub", "arith.subf"),
    ("llvm.fmul", "arith.mulf"),
    ("llvm.fdiv", "arith.divf"),
    ("llvm.frem", "arith.remf"),
    ("llvm.fneg", "arith.negf"),
    ("llvm.zext", "arith.extui"),
    ("llvm.sext", "arith.extsi"),
    ("llvm.trunc", "arith.trunci"),
    ("llvm.fpext", "arith.extf"),
    ("llvm.fptrunc", "arith.truncf"),
    ("llvm.fptosi", "arith.fptosi"),
    ("llvm.fptoui", "arith.fptoui"),
    ("llvm.sitofp", "arith.sitofp"),
    ("llvm.uitofp", "arith.uitofp"),
    ("llvm.select", "arith.select"),
    // intrinsics that are one op
    ("llvm.intr.fabs", "math.absf"),
    ("llvm.intr.sqrt", "math.sqrt"),
    ("llvm.intr.exp", "math.exp"),
    ("llvm.intr.exp2", "math.exp2"),
    ("llvm.intr.log", "math.log"),
    ("llvm.intr.log2", "math.log2"),
    ("llvm.intr.log10", "math.log10"),
    ("llvm.intr.sin", "math.sin"),
    ("llvm.intr.cos", "math.cos"),
    ("llvm.intr.tan", "math.tan"),
    ("llvm.intr.pow", "math.powf"),
    ("llvm.intr.powi", "math.fpowi"),
    ("llvm.intr.floor", "math.floor"),
    ("llvm.intr.ceil", "math.ceil"),
    ("llvm.intr.round", "math.round"),
    ("llvm.intr.roundeven", "math.roundeven"),
    ("llvm.intr.trunc", "math.trunc"),
    ("llvm.intr.rint", "math.roundeven"),
    ("llvm.intr.nearbyint", "math.roundeven"),
    ("llvm.intr.fma", "math.fma"),
    ("llvm.intr.fmuladd", "math.fma"),
    ("llvm.intr.copysign", "math.copysign"),
    ("llvm.intr.minnum", "arith.minnumf"),
    ("llvm.intr.maxnum", "arith.maxnumf"),
    ("llvm.intr.minimum", "arith.minimumf"),
    ("llvm.intr.maximum", "arith.maximumf"),
    ("llvm.intr.smax", "arith.maxsi"),
    ("llvm.intr.smin", "arith.minsi"),
    ("llvm.intr.umax", "arith.maxui"),
    ("llvm.intr.umin", "arith.minui"),
    ("llvm.intr.ctpop", "math.ctpop"),
    ("llvm.intr.bswap", "math.bswap"),
    ("llvm.intr.acos", "math.acos"),
    ("llvm.intr.asin", "math.asin"),
    ("llvm.intr.atan", "math.atan"),
    ("llvm.intr.atan2", "math.atan2"),
    ("llvm.intr.sinh", "math.sinh"),
    ("llvm.intr.cosh", "math.cosh"),
    ("llvm.intr.tanh", "math.tanh"),
    ("llvm.intr.ldexp", "arith.scaleb"),
];

/// The integer vector reductions and their `vector.reduction` kinds.
const REDUCTIONS: &[(&str, &str)] = &[
    ("llvm.intr.vector.reduce.add", "add"),
    ("llvm.intr.vector.reduce.mul", "mul"),
    ("llvm.intr.vector.reduce.and", "and"),
    ("llvm.intr.vector.reduce.or", "or"),
    ("llvm.intr.vector.reduce.xor", "xor"),
    ("llvm.intr.vector.reduce.smax", "maxsi"),
    ("llvm.intr.vector.reduce.smin", "minsi"),
    ("llvm.intr.vector.reduce.umax", "maxui"),
    ("llvm.intr.vector.reduce.umin", "minui"),
    ("llvm.intr.vector.reduce.fmax", "maxnumf"),
    ("llvm.intr.vector.reduce.fmin", "minnumf"),
    ("llvm.intr.vector.reduce.fmaximum", "maximumf"),
    ("llvm.intr.vector.reduce.fminimum", "minimumf"),
];

/// Every op [`patterns`] removes.
pub fn lowered() -> &'static [&'static str] {
    static L: std::sync::OnceLock<&'static [&'static str]> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        let mut names: Vec<&'static str> = ARITH.iter().map(|(n, _)| *n).chain(REDUCTIONS.iter().map(|(n, _)| *n)).collect();
        names.extend([
            "llvm.bitcast", "llvm.icmp", "llvm.fcmp", "llvm.freeze", "llvm.mlir.constant", "llvm.mlir.zero", "llvm.extractvalue", "llvm.insertvalue", "llvm.mlir.undef", "llvm.mlir.poison", "llvm.extractelement", "llvm.insertelement",
            "llvm.shufflevector", "llvm.fence", "llvm.br",
            "llvm.cond_br", "llvm.switch", "llvm.return", "llvm.call", "llvm.intr.abs", "llvm.intr.memcpy", "llvm.intr.memset", "llvm.intr.expect", "llvm.intr.lifetime.start",
            "llvm.intr.lifetime.end", "llvm.intr.ctlz", "llvm.intr.cttz", "llvm.intr.memcpy.inline", "llvm.intr.memset.inline", "llvm.intr.smulh", "llvm.intr.umulh",
            "llvm.intr.lrint", "llvm.intr.llrint", "llvm.intr.lround", "llvm.intr.llround", "llvm.intr.ucmp", "llvm.intr.scmp", "llvm.intr.fshl", "llvm.intr.fshr", "llvm.intr.trap",
            "llvm.intr.debugtrap", "llvm.intr.ubsantrap", "llvm.intr.annotation", "llvm.intr.dbg.declare", "llvm.intr.dbg.value", "llvm.intr.dbg.label",
            "llvm.intr.experimental.noalias.scope.decl", "llvm.intr.arithmetic.fence",
        ]);
        names.extend(super::intrinsics::NAMES.iter().copied());
        Box::leak(names.into_boxed_slice())
    })
}

pub(super) fn operands_of(rw: &Rw, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

pub(super) fn result_ty(rw: &Rw, op: OpId) -> Option<TypeId> {
    Some(rw.module().value(*rw.results(op).first()?).ty)
}

pub(super) fn int_attr(rw: &Rw, op: OpId, key: &str) -> Option<i64> {
    match rw.m().attr(op, key)? {
        AttrValue::Int(id, _) => rw.module().integer(*id)?.to_i64(),
        AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value)? {
            AttrValue::Int(id, _) => rw.module().integer(*id)?.to_i64(),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn str_attr(rw: &Rw, text: &str) -> crate::parser::ir::ids::AttrId {
    let id = rw.module().intern_string(text);
    rw.ctx().intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
}

pub(super) fn int_const(rw: &mut Rw, op: OpId, n: i128, ty: TypeId) -> ValueId {
    let id = rw.module().intern_int(n);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    rw.constant(op, typed, ty)
}

pub(super) fn made(rw: &mut Rw, op: OpId, spec: OpSpec) -> ValueId {
    let o = rw.create_before(op, spec);
    rw.results(o).first().copied().unwrap_or(ValueId::INVALID)
}

/// The numbers of MLIR's `ICmpPredicate` (they are not LLVM IR's).
const INT_PREDICATES: [&str; 10] = ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"];
const FLOAT_PREDICATES: [&str; 16] = ["false", "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule", "une", "uno", "true"];

pub fn patterns(set: &mut PatternSet) {
    super::intrinsics::patterns(set);
    more_patterns(set);
    aggregate_patterns(set);
    for &(name, to) in ARITH {
        set.on(name).named("llvm-to-core").run(move |rw, op| {
            let operands = operands_of(rw, op);
            let ty = result_ty(rw, op)?;
            // a conversion of one operand and a binary op look alike here: the operands and the result type are what they are
            rw.replace_with(op, OpSpec::new(to).operands(&operands).result(ty))
        });
    }
    set.on("llvm.bitcast").named("llvm-to-core").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let from_ty = rw.module().value(x).ty;
        let to_ty = result_ty(rw, op)?;
        let from_kind = rw.ctx().get_type(from_ty.base()).cloned()?;
        let to_kind = rw.ctx().get_type(to_ty.base()).cloned()?;
        match (&from_kind, &to_kind) {
            // Packed mask -> integer bitmask: `llvm.bitcast %m : vector<Nxi1> to iN`.
            (Type::Vector { elem, dims }, Type::Integer(bits))
                if matches!(rw.ctx().get_type(elem.base()), Some(Type::Integer(1)))
                    && dims.len() == 1
                    && matches!(dims[0], crate::parser::ir::types::VecDim::Fixed(n) if n as u32 == *bits) =>
            {
                let n = *bits as usize;
                let i1_ty = *elem;
                let idx_ty = rw.ctx().intern_type(Type::Index);
                let mut acc = int_const(rw, op, 0, to_ty);
                for k in 0..n {
                    let idx = int_const(rw, op, k as i128, idx_ty);
                    let lane = made(rw, op, OpSpec::new("vector.extractelement").operands(&[x, idx]).result(i1_ty));
                    let ext = if n == 1 {
                        lane
                    } else {
                        made(rw, op, OpSpec::new("arith.extui").operand(lane).result(to_ty))
                    };
                    let shifted = if k == 0 {
                        ext
                    } else {
                        let sh = int_const(rw, op, k as i128, to_ty);
                        made(rw, op, OpSpec::new("arith.shli").operands(&[ext, sh]).result(to_ty))
                    };
                    acc = if k == 0 {
                        shifted
                    } else {
                        made(rw, op, OpSpec::new("arith.ori").operands(&[acc, shifted]).result(to_ty))
                    };
                }
                rw.replace(op, &[acc])
            }
            // Integer bitmask -> packed mask: `llvm.bitcast %b : iN to vector<Nxi1>`.
            (Type::Integer(bits), Type::Vector { elem, dims })
                if matches!(rw.ctx().get_type(elem.base()), Some(Type::Integer(1)))
                    && dims.len() == 1
                    && matches!(dims[0], crate::parser::ir::types::VecDim::Fixed(n) if n as u32 == *bits) =>
            {
                let n = *bits as usize;
                let i1_ty = *elem;
                let idx_ty = rw.ctx().intern_type(Type::Index);
                let false_v = int_const(rw, op, 0, i1_ty);
                let mut vec_v = made(rw, op, OpSpec::new("vector.splat").operand(false_v).result(to_ty));
                for k in 0..n {
                    let shifted = if k == 0 {
                        x
                    } else {
                        let sh = int_const(rw, op, k as i128, from_ty);
                        made(rw, op, OpSpec::new("arith.shrui").operands(&[x, sh]).result(from_ty))
                    };
                    let bit = if n == 1 {
                        shifted
                    } else {
                        made(rw, op, OpSpec::new("arith.trunci").operand(shifted).result(i1_ty))
                    };
                    let idx = int_const(rw, op, k as i128, idx_ty);
                    vec_v = made(rw, op, OpSpec::new("vector.insertelement").operands(&[bit, vec_v, idx]).result(to_ty));
                }
                rw.replace(op, &[vec_v])
            }
            (Type::Vector { .. }, Type::Vector { .. }) => {
                rw.replace_with(op, OpSpec::new("vector.bitcast").operand(x).result(to_ty))
            }
            _ => rw.replace_with(op, OpSpec::new("arith.bitcast").operand(x).result(to_ty)),
        }
    });
    set.on("llvm.icmp").named("llvm-to-core").run(|rw, op| {
        let mut operands = operands_of(rw, op);
        let ty = result_ty(rw, op)?;
        let word = INT_PREDICATES.get(usize::try_from(int_attr(rw, op, "predicate")?).ok()?)?;
        let p = str_attr(rw, word);
        if operands
            .first()
            .is_some_and(|&v| matches!(rw.ctx().get_type(rw.module().value(v).ty.base()), Some(Type::Ptr)))
        {
            let word_ty = rw.ctx().intern_type(Type::Integer(rw.module().target.pointer_width()));
            for v in &mut operands {
                *v = made(rw, op, OpSpec::new("llvm.ptrtoint").operand(*v).result(word_ty));
            }
        }
        rw.replace_with(op, OpSpec::new("arith.cmpi").operands(&operands).result(ty).attr("predicate", p))
    });
    set.on("llvm.fcmp").named("llvm-to-core").run(|rw, op| {
        let operands = operands_of(rw, op);
        let ty = result_ty(rw, op)?;
        let word = FLOAT_PREDICATES.get(usize::try_from(int_attr(rw, op, "predicate")?).ok()?)?;
        let p = str_attr(rw, word);
        rw.replace_with(op, OpSpec::new("arith.cmpf").operands(&operands).result(ty).attr("predicate", p))
    });
    set.on("llvm.freeze").named("llvm-to-core").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        rw.replace(op, &[x])
    });
    set.on("llvm.mlir.constant").named("llvm-to-core").run(|rw, op| {
        let value = rw.m().attr(op, "value")?.clone();
        let ty = result_ty(rw, op)?;
        // an attribute that is a number of the type (`5 : i32`, `true`) is a constant; a struct, a string or an array is not one here
        let value = match value {
            AttrValue::Typed { .. } | AttrValue::Dense { .. } => value,
            AttrValue::Int(..) | AttrValue::Real(..) | AttrValue::Bool(..) => {
                let inner = rw.ctx().intern_attr(value);
                AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID }
            }
            _ => return None,
        };
        let attr = rw.ctx().intern_attr(value);
        rw.replace_with(op, OpSpec::new("arith.constant").result(ty).attr("value", attr))
    });
    for name in ["llvm.mlir.undef", "llvm.mlir.poison"] {
        set.on(name).named("llvm-to-core").run(|rw, op| {
            let ty = result_ty(rw, op)?;
            rw.replace_with(op, OpSpec::new("ub.poison").result(ty))
        });
    }
    set.on("llvm.mlir.zero").named("llvm-to-core").run(|rw, op| {
        let ty = result_ty(rw, op)?;
        let zero = zero_of(rw, op, ty)?;
        rw.replace(op, &[zero])
    });
    set.on("llvm.extractelement").named("llvm-to-core").run(|rw, op| {
        let [v, i] = rw.operands::<2>(op)?;
        let ty = result_ty(rw, op)?;
        let index = rw.ctx().intern_type(Type::Index);
        let at = made(rw, op, OpSpec::new("arith.index_cast").operand(i).result(index));
        rw.replace_with(op, OpSpec::new("vector.extractelement").operands(&[v, at]).result(ty))
    });
    set.on("llvm.insertelement").named("llvm-to-core").run(|rw, op| {
        let [v, x, i] = rw.operands::<3>(op)?;
        let ty = result_ty(rw, op)?;
        let index = rw.ctx().intern_type(Type::Index);
        let at = made(rw, op, OpSpec::new("arith.index_cast").operand(i).result(index));
        rw.replace_with(op, OpSpec::new("vector.insertelement").operands(&[x, v, at]).result(ty))
    });
    set.on("llvm.shufflevector").named("llvm-to-core").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        let ty = result_ty(rw, op)?;
        let AttrValue::DenseArray { values, span, .. } = rw.m().attr(op, "mask")?.clone() else { return None };
        // a mask entry of -1 is a lane nothing says anything about: not a shuffle `vector` has
        if values.iter().any(|v| matches!(v, AttrValue::Int(id, _) if rw.module().integer(*id).is_some_and(|n| *n < 0))) {
            return None;
        }
        let mask = rw.ctx().intern_attr(AttrValue::List(values, span));
        rw.replace_with(op, OpSpec::new("vector.shuffle").operands(&[a, b]).result(ty).attr("mask", mask))
    });
    set.on("llvm.fence").named("llvm-to-core").run(|rw, op| rw.erase(op));
    // control flow
    set.on("llvm.br").named("llvm-to-core").run(|rw, op| {
        let target = rw.module().op(op).successors.first()?;
        let (block, args) = (target.block, target.args.iter().map(|u| u.value).collect::<Vec<_>>());
        rw.replace_with(op, OpSpec::new("cf.br").successor(block, &args))
    });
    set.on("llvm.cond_br").named("llvm-to-core").run(|rw, op| {
        let [c] = <[ValueId; 1]>::try_from(operands_of(rw, op)).ok()?;
        let successors = &rw.module().op(op).successors;
        let (yes, no) = (successors.first()?, successors.get(1)?);
        let (yb, ya) = (yes.block, yes.args.iter().map(|u| u.value).collect::<Vec<_>>());
        let (nb, na) = (no.block, no.args.iter().map(|u| u.value).collect::<Vec<_>>());
        rw.replace_with(op, OpSpec::new("cf.cond_br").operand(c).successor(yb, &ya).successor(nb, &na))
    });
    set.on("llvm.switch").named("llvm-to-core").run(|rw, op| {
        use crate::parser::ir::{attr::DenseData, dense::unpack_int};
        let [flag] = <[ValueId; 1]>::try_from(operands_of(rw, op)).ok()?;
        let flag_ty = rw.module().value(flag).ty;
        // the case values: `dense<[1, 2]>`, one per successor after the default
        let values: Vec<i128> = match rw.m().attr(op, "case_values")? {
            AttrValue::Dense { data: DenseData::Packed { count, .. }, .. } => {
                let data = match rw.m().attr(op, "case_values")? {
                    AttrValue::Dense { data, .. } => data,
                    _ => return None,
                };
                (0..*count).map(|i| unpack_int(rw.ctx(), data, i).map(i128::from)).collect::<Option<_>>()?
            }
            AttrValue::Dense { data: DenseData::Ints(v), .. } => v.clone(),
            AttrValue::Dense { data: DenseData::Splat(one), .. } => match &**one {
                AttrValue::Int(id, _) => vec![rw.module().integer(*id)?.to_i128()?],
                _ => return None,
            },
            _ => return None,
        };
        let successors: Vec<_> = rw.module().op(op).successors.iter().map(|s| (s.block, s.args.iter().map(|u| u.value).collect::<Vec<_>>())).collect();
        if successors.len() != values.len() + 1 {
            return None;
        }
        let typed: Vec<AttrValue> = values
            .iter()
            .map(|&n| {
                let id = rw.module().intern_int(n);
                let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                AttrValue::Typed { value: inner, ty: flag_ty, span: TokenSpanIndex::INVALID }
            })
            .collect();
        let list = rw.ctx().intern_attr(AttrValue::List(typed, TokenSpanIndex::INVALID));
        let mut spec = OpSpec::new("cf.switch").operand(flag).attr("case_values", list);
        for (block, args) in &successors {
            spec = spec.successor(*block, args);
        }
        rw.replace_with(op, spec)
    });
    set.on("llvm.return").named("llvm-to-core").run(|rw, op| {
        let operands = operands_of(rw, op);
        rw.replace_with(op, OpSpec::new("func.return").operands(&operands))
    });
    set.on("llvm.call").named("llvm-to-core").run(|rw, op| {
        let operands = operands_of(rw, op);
        let callee = rw.m().attr(op, "callee")?.clone();
        if !matches!(callee, AttrValue::SymbolRef(..)) {
            return None;
        }
        let attr = rw.ctx().intern_attr(callee);
        let mut spec = OpSpec::new("func.call").operands(&operands).attr("callee", attr);
        if let Some(ty) = result_ty(rw, op) {
            spec = spec.result(ty);
        }
        rw.replace_with(op, spec)
    });
    // intrinsics
    set.on("llvm.intr.abs").named("llvm-to-core").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let ty = result_ty(rw, op)?;
        rw.replace_with(op, OpSpec::new("math.absi").operand(x).result(ty))
    });
    for (name, to) in [("llvm.intr.ctlz", "math.ctlz"), ("llvm.intr.cttz", "math.cttz")] {
        set.on(name).named("llvm-to-core").run(move |rw, op| {
            let operands = operands_of(rw, op);
            let x = *operands.first()?;
            let ty = result_ty(rw, op)?;
            rw.replace_with(op, OpSpec::new(to).operand(x).result(ty))
        });
    }
    set.on("llvm.intr.expect").named("llvm-to-core").run(|rw, op| {
        let [x, _] = rw.operands::<2>(op)?;
        rw.replace(op, &[x])
    });
    for name in ["llvm.intr.lifetime.start", "llvm.intr.lifetime.end"] {
        set.on(name).named("llvm-to-core").run(|rw, op| rw.erase(op));
    }
    for &(name, kind) in REDUCTIONS {
        set.on(name).named("llvm-to-core").run(move |rw, op| {
            let [v] = rw.operands::<1>(op)?;
            let ty = result_ty(rw, op)?;
            let k = str_attr(rw, kind);
            rw.replace_with(op, OpSpec::new("vector.reduction").operand(v).result(ty).attr("kind", k))
        });
    }
}

/// An `scf.for` over `0..count` whose body `body(rw, iv_block, iv)` fills (the loop's own `scf.yield` ends it).
pub(super) fn byte_loop(rw: &mut Rw, op: OpId, count: ValueId, body: impl FnOnce(&mut Rw, crate::parser::ir::ids::BlockId, ValueId) -> Option<()>) -> Option<()> {
    let index = rw.ctx().intern_type(Type::Index);
    let bytes = made(rw, op, OpSpec::new("arith.index_cast").operand(count).result(index));
    let (zero, one) = (int_const(rw, op, 0, index), int_const(rw, op, 1, index));
    let each = rw.create_before(op, OpSpec::new("scf.for").operands(&[zero, bytes, one]));
    let (_, block) = rw.create_region(each, &[index]);
    let iv = rw.block_args(block)[0];
    body(rw, block, iv)?;
    rw.create_at_end(block, OpSpec::new("scf.yield"));
    Some(())
}

pub(super) fn at_end(rw: &mut Rw, block: crate::parser::ir::ids::BlockId, spec: OpSpec) -> ValueId {
    let o = rw.create_at_end(block, spec);
    rw.results(o).first().copied().unwrap_or(ValueId::INVALID)
}

pub(super) fn byte_attr(rw: &Rw, ty: TypeId) -> crate::parser::ir::ids::AttrId {
    rw.ctx().intern_attr(AttrValue::Type(ty, TokenSpanIndex::INVALID))
}

pub fn more_patterns(set: &mut PatternSet) {
    for name in ["llvm.intr.memcpy", "llvm.intr.memcpy.inline"] {
        set.on(name).named("llvm-to-core").run(|rw, op| {
            let [dst, src, len] = rw.operands::<3>(op)?;
            let i8t = rw.ctx().intern_type(Type::Integer(8));
            let ptr = rw.module().value(dst).ty;
            let elem = byte_attr(rw, i8t);
            byte_loop(rw, op, len, |rw, block, iv| {
                let from = at_end(rw, block, OpSpec::new("llvm.getelementptr").operands(&[src, iv]).result(ptr).attr("elem_type", elem).attr("rawConstantIndices", crate::parser::dialects::llvm::build::dynamic_index(rw.ctx(), rw.module())));
                let to = at_end(rw, block, OpSpec::new("llvm.getelementptr").operands(&[dst, iv]).result(ptr).attr("elem_type", elem).attr("rawConstantIndices", crate::parser::dialects::llvm::build::dynamic_index(rw.ctx(), rw.module())));
                let byte = at_end(rw, block, OpSpec::new("llvm.load").operand(from).result(i8t));
                rw.create_at_end(block, OpSpec::new("llvm.store").operands(&[byte, to]));
                Some(())
            })?;
            rw.erase(op)
        });
    }
    for name in ["llvm.intr.memset", "llvm.intr.memset.inline"] {
        set.on(name).named("llvm-to-core").run(|rw, op| {
            let [dst, value, len] = rw.operands::<3>(op)?;
            let is_volatile = matches!(
                rw.ctx().get_attr(rw.module().op(op).attrs),
                Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, v)| {
                    rw.module().get_string(*k) == "isVolatile"
                        && matches!(rw.ctx().get_attr(*v), Some(AttrValue::Bool(true, _)))
                })
            );
            let i8t = rw.ctx().intern_type(Type::Integer(8));
            let ptr = rw.module().value(dst).ty;
            let elem = byte_attr(rw, i8t);
            let vol = is_volatile.then(|| rw.ctx().intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID)));
            byte_loop(rw, op, len, |rw, block, iv| {
                let to = at_end(rw, block, OpSpec::new("llvm.getelementptr").operands(&[dst, iv]).result(ptr).attr("elem_type", elem).attr("rawConstantIndices", crate::parser::dialects::llvm::build::dynamic_index(rw.ctx(), rw.module())));
                let mut store = OpSpec::new("llvm.store").operands(&[value, to]);
                if let Some(v) = vol {
                    store = store.attr("volatile", v);
                }
                rw.create_at_end(block, store);
                Some(())
            })?;
            rw.erase(op)
        });
    }
    for (name, extended) in [("llvm.intr.smulh", "arith.mulsi_extended"), ("llvm.intr.umulh", "arith.mului_extended")] {
        set.on(name).named("llvm-to-core").run(move |rw, op| {
            let [a, b] = rw.operands::<2>(op)?;
            let ty = result_ty(rw, op)?;
            let both = rw.create_before(op, OpSpec::new(extended).operands(&[a, b]).result(ty).result(ty));
            let high = rw.results(both).get(1).copied()?;
            rw.replace(op, &[high])
        });
    }
    // a rounding to an integer: the rounded float, converted
    for (name, round) in [("llvm.intr.lrint", "math.roundeven"), ("llvm.intr.llrint", "math.roundeven"), ("llvm.intr.lround", "math.round"), ("llvm.intr.llround", "math.round")] {
        set.on(name).named("llvm-to-core").run(move |rw, op| {
            let [x] = rw.operands::<1>(op)?;
            let ty = result_ty(rw, op)?;
            let fty = rw.module().value(x).ty;
            let r = made(rw, op, OpSpec::new(round).operand(x).result(fty));
            rw.replace_with(op, OpSpec::new("arith.fptosi").operand(r).result(ty))
        });
    }
    // `ucmp`/`scmp`: -1, 0 or 1
    for (name, lt, gt) in [("llvm.intr.ucmp", "ult", "ugt"), ("llvm.intr.scmp", "slt", "sgt")] {
        set.on(name).named("llvm-to-core").run(move |rw, op| {
            let [a, b] = rw.operands::<2>(op)?;
            let ty = result_ty(rw, op)?;
            let i1 = rw.ctx().intern_type(Type::Integer(1));
            let operand_ty = rw.module().value(a).ty;
            let _ = operand_ty;
            let p = str_attr(rw, lt);
            let less = made(rw, op, OpSpec::new("arith.cmpi").operands(&[a, b]).result(i1).attr("predicate", p));
            let q = str_attr(rw, gt);
            let greater = made(rw, op, OpSpec::new("arith.cmpi").operands(&[a, b]).result(i1).attr("predicate", q));
            let (minus, zero, plus) = (int_const(rw, op, -1, ty), int_const(rw, op, 0, ty), int_const(rw, op, 1, ty));
            let up = made(rw, op, OpSpec::new("arith.select").operands(&[greater, plus, zero]).result(ty));
            rw.replace_with(op, OpSpec::new("arith.select").operands(&[less, minus, up]).result(ty))
        });
    }
    // funnel shifts: `fshl(a, b, s)` is the top `w` bits of `(a:b) << (s mod w)`
    for (name, left) in [("llvm.intr.fshl", true), ("llvm.intr.fshr", false)] {
        set.on(name).named("llvm-to-core").run(move |rw, op| {
            let [a, b, s] = rw.operands::<3>(op)?;
            let ty = result_ty(rw, op)?;
            let width = match rw.ctx().get_type(ty.base())? {
                Type::Integer(n) => i128::from(*n),
                _ => return None,
            };
            let w = int_const(rw, op, width, ty);
            let m = made(rw, op, OpSpec::new("arith.remui").operands(&[s, w]).result(ty));
            let back = made(rw, op, OpSpec::new("arith.subi").operands(&[w, m]).result(ty));
            let zero = int_const(rw, op, 0, ty);
            let i1 = rw.ctx().intern_type(Type::Integer(1));
            let p = str_attr(rw, "eq");
            let none = made(rw, op, OpSpec::new("arith.cmpi").operands(&[m, zero]).result(i1).attr("predicate", p));
            let (first, second, shift_first, shift_second) = if left { (a, b, "arith.shli", "arith.shrui") } else { (b, a, "arith.shrui", "arith.shli") };
            let hi = made(rw, op, OpSpec::new(shift_first).operands(&[first, m]).result(ty));
            // Guard `back` against shifting by `width` when `m == 0` (which traps in the VM / is poison in LLVM).
            let safe_back = made(rw, op, OpSpec::new("arith.select").operands(&[none, zero, back]).result(ty));
            let lo = made(rw, op, OpSpec::new(shift_second).operands(&[second, safe_back]).result(ty));
            let lo = made(rw, op, OpSpec::new("arith.select").operands(&[none, zero, lo]).result(ty));
            rw.replace_with(op, OpSpec::new("arith.ori").operands(&[hi, lo]).result(ty))
        });
    }
    for name in ["llvm.intr.trap", "llvm.intr.debugtrap", "llvm.intr.ubsantrap"] {
        set.on(name).named("llvm-to-core").run(|rw, op| rw.replace_with(op, OpSpec::new("llvm.unreachable")));
    }
    for name in [
        "llvm.intr.annotation", "llvm.intr.dbg.declare", "llvm.intr.dbg.value", "llvm.intr.dbg.label", "llvm.intr.experimental.noalias.scope.decl",
    ] {
        set.on(name).named("llvm-to-core").run(|rw, op| {
            // what the op produces (an annotation gives its value back) is the value it was given
            let operands = operands_of(rw, op);
            if rw.results(op).is_empty() {
                rw.erase(op)
            } else {
                rw.replace(op, &operands[..1])
            }
        });
    }
    set.on("llvm.intr.arithmetic.fence").named("llvm-to-core").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        rw.replace(op, &[x])
    });
}

/// The zero of a type: a number's, the null pointer, or the aggregate of the zeros of its parts.
pub(super) fn zero_of(rw: &mut Rw, op: OpId, ty: TypeId) -> Option<ValueId> {
    match rw.ctx().get_type(ty.base())?.clone() {
        Type::Integer(_) | Type::Index => Some(int_const(rw, op, 0, ty)),
        Type::Ptr => {
            // the null address: the integer 0 of an address's width, as an address
            let wide = rw.ctx().intern_type(Type::Integer(rw.module().target.pointer_width()));
            let zero = int_const(rw, op, 0, wide);
            Some(made(rw, op, OpSpec::new("llvm.inttoptr").operand(zero).result(ty)))
        }
        Type::Float(_) => {
            let real = dark_lang_common::value_store::Real::new(rug::Integer::from(0), rug::Integer::from(0), true);
            let id = rw.module().buf.value_store.intern_real(real);
            let inner = rw.ctx().intern_attr(AttrValue::Real(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            Some(rw.constant(op, typed, ty))
        }
        Type::Struct { fields, .. } => {
            let parts: Vec<ValueId> = fields.iter().map(|f| zero_of(rw, op, f.ty)).collect::<Option<_>>()?;
            Some(made(rw, op, OpSpec::new("struct.make").operands(&parts).result(ty)))
        }
        Type::Array { elem, len } => {
            let n = len.value()? as usize;
            let one = zero_of(rw, op, elem)?;
            Some(made(rw, op, OpSpec::new("array.make").operands(&vec![one; n]).result(ty)))
        }
        _ => None,
    }
}

/// The name of position `i` in an aggregate (`"0"`, `"1"`), and the type of that part.
fn part(rw: &Rw, ty: TypeId, i: usize) -> Option<(&'static str, TypeId)> {
    let name = |i: usize| -> &'static str { Box::leak(i.to_string().into_boxed_str()) };
    match rw.ctx().get_type(ty.base())? {
        Type::Struct { fields, .. } => Some((name(i), fields.get(i)?.ty)),
        Type::Array { elem, .. } => Some((name(i), *elem)),
        _ => None,
    }
}

fn positions(rw: &Rw, op: OpId) -> Option<Vec<usize>> {
    match rw.m().attr(op, "position")? {
        AttrValue::DenseArray { values, .. } | AttrValue::List(values, _) => values
            .iter()
            .map(|v| match v {
                AttrValue::Int(id, _) => rw.module().integer(*id).and_then(|n| n.to_usize()),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn is_array(rw: &Rw, ty: TypeId) -> bool {
    matches!(rw.ctx().get_type(ty.base()), Some(Type::Array { .. }))
}

pub fn aggregate_patterns(set: &mut PatternSet) {
    // `extractvalue %agg[1, 0]`: one extraction for each position
    set.on("llvm.extractvalue").named("llvm-to-core").run(|rw, op| {
        let [mut current] = <[ValueId; 1]>::try_from(operands_of(rw, op)).ok()?;
        let path = positions(rw, op)?;
        let (last, init) = path.split_last()?;
        for &i in init {
            let ty = rw.module().value(current).ty;
            let (field, inner) = part(rw, ty, i)?;
            let f = str_attr(rw, field);
            let name = if is_array(rw, ty) { "array.extract" } else { "struct.extract" };
            current = made(rw, op, OpSpec::new(name).operand(current).result(inner).attr("field", f));
        }
        let ty = rw.module().value(current).ty;
        let (field, inner) = part(rw, ty, *last)?;
        let f = str_attr(rw, field);
        let name = if is_array(rw, ty) { "array.extract" } else { "struct.extract" };
        rw.replace_with(op, OpSpec::new(name).operand(current).result(inner).attr("field", f))
    });
    // `insertvalue %v, %agg[1, 0]`: the innermost part is replaced, and each container above it takes the new one
    set.on("llvm.insertvalue").named("llvm-to-core").run(|rw, op| {
        let [container, value] = rw.operands::<2>(op)?;
        let path = positions(rw, op)?;
        // the containers on the way down
        let mut chain = vec![container];
        for &i in &path[..path.len().checked_sub(1)?] {
            let ty = rw.module().value(*chain.last()?).ty;
            let (field, inner) = part(rw, ty, i)?;
            let f = str_attr(rw, field);
            let name = if is_array(rw, ty) { "array.extract" } else { "struct.extract" };
            chain.push(made(rw, op, OpSpec::new(name).operand(*chain.last()?).result(inner).attr("field", f)));
        }
        let mut new = value;
        for (depth, &i) in path.iter().enumerate().rev() {
            let c = chain[depth];
            let ty = rw.module().value(c).ty;
            let (field, _) = part(rw, ty, i)?;
            let f = str_attr(rw, field);
            let name = if is_array(rw, ty) { "array.insert" } else { "struct.insert" };
            let spec = OpSpec::new(name).operands(&[new, c]).result(ty).attr("field", f);
            if depth == 0 {
                return rw.replace_with(op, spec);
            }
            new = made(rw, op, spec);
        }
        None
    });
}
