//! A second interpreter, for functions that only compute with numbers.
//!
//! The first one (`run_core`) holds every value as a [`Value`] (a tagged 16 byte enum that may own memory), asks each op's dialect when it is not a plain
//! scalar op, and keeps an [`Activation`] for each call. A function that is all integers, floats and addresses, with ops that cannot fail, needs none of
//! that: its registers are plain 64 bit words, its ops are a flat list, and a call is a frame of words on one stack.
//!
//! A function qualifies when every op of it is a plain scalar one (`Fast`), nothing in it can fail while it runs (a division is by a constant that is
//! neither zero nor -1, a shift is by a constant less than the width), it takes nothing from the stack of allocas, and every function it calls
//! qualifies too (a function that calls itself does; two that call each other do not). Whether the engine is used is decided when a call starts: not while
//! a debugger is installed or memory is checked (both want each op as the first interpreter runs it).
//!
//! The same things happen as in the first interpreter, in the same places: calls are told to the hook that counts them (and a callee that has native code
//! is called as native code), the entries of blocks are counted (what the JIT reads to find the blocks that never ran), and a loop that runs hot is
//! offered to the OSR hook, which may continue the function in native code.

use std::sync::{Arc, OnceLock};

use smallvec::SmallVec;

use super::{
    Callable, FuncId, IN_VM, Unit, Value, Vm, heap, code, code::{Bin, Dv, FBin, FPred, Fast, Mem, Pred, Sh}, num::{mask, sext}, osr,
};
use crate::parser::ir::{ids::OpId, types::{FloatKind, Type}};

const NONE: u32 = u32::MAX;

/// What a value is, in the engine's words: one word for an integer of up to 64 bits (or an address), one for a float of up to 64 bits (its bits), two
/// for an integer of 65 to 128 bits (low word, high word: the value in its slot and the slot `hi` names).
#[derive(Clone, Copy, PartialEq)]
enum Ty {
    Int,
    Float,
    Wide(u32),
    /// A value that does not fit words (an integer of more than 128 bits, an `f80` or `f128`): a [`Value`] in the frame's boxed registers, `hi` is its index.
    Boxed,
}

/// A parameter: its slot, the slot of its high word when it is wide, and what it is.
#[derive(Clone, Copy)]
struct Param {
    lo: u32,
    hi: u32,
    ty: Ty,
}

fn mask128(bits: u32) -> u128 {
    if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 }
}

fn sext128(x: u128, bits: u32) -> i128 {
    if bits == 0 || bits >= 128 { x as i128 } else { ((x << (128 - bits)) as i128) >> (128 - bits) }
}

/// The words of a value, as the first interpreter holds it.
fn words_of(v: &Value, ty: Ty) -> Option<(i64, i64)> {
    match (v, ty) {
        (Value::Int(n), Ty::Int) => Some((*n, 0)),
        (Value::Float(f), Ty::Float) => Some((f.to_bits() as i64, 0)),
        (Value::Wide(n), Ty::Wide(_)) => {
            let x = n.to_u128_wrapping();
            Some((x as u64 as i64, (x >> 64) as u64 as i64))
        }
        (Value::Wide(_) | Value::BigFloat(_), Ty::Boxed) => Some((0, 0)),
        _ => None,
    }
}

fn value_from(lo: i64, hi: i64, ty: Ty) -> Value {
    match ty {
        Ty::Int => Value::Int(lo),
        Ty::Float => Value::Float(f64::from_bits(lo as u64)),
        Ty::Wide(_) => Value::Wide(Arc::new(rug::Integer::from(((hi as u64 as u128) << 64) | (lo as u64 as u128)))),
        // (a boxed value is not made from words)
        Ty::Boxed => Value::Int(0),
    }
}

/// Where a branch goes and what it passes: `(from slot, to slot)` for each block argument.
struct Edge {
    pc: u32,
    block: u32,
    /// A branch back to a block at or before this one: a loop header.
    back: bool,
    moves: Vec<(u32, u32)>,
    /// The boxed registers that move: (from, to) indexes.
    bmoves: Vec<(u32, u32)>,
    /// A move reads what an earlier move wrote: all are read first.
    parallel: bool,
}

enum Op {
    Const { d: u32, v: i64 },
    /// `+`, `-`, `*` of numbers of `m`'s width (the result is cut to it).
    Add { d: u32, a: u32, b: u32, m: u64 },
    Sub { d: u32, a: u32, b: u32, m: u64 },
    Mul { d: u32, a: u32, b: u32, m: u64 },
    And { d: u32, a: u32, b: u32 },
    Or { d: u32, a: u32, b: u32 },
    Xor { d: u32, a: u32, b: u32 },
    Cmp { pred: Pred, d: u32, a: u32, b: u32, bits: u32 },
    FCmp { pred: FPred, d: u32, a: u32, b: u32 },
    Cast { signed: bool, d: u32, s: u32, from: u32, to: u32 },
    Select { d: u32, c: u32, a: u32, b: u32 },
    Shift { op: Sh, d: u32, a: u32, by: u32, bits: u32 },
    /// A division by a constant that is neither zero nor -1: `y` is the divisor as the width holds it.
    Div { op: Dv, d: u32, a: u32, y: i64, bits: u32 },
    Float { op: FBin, d: u32, a: u32, b: u32, single: bool },
    Offset { d: u32, base: u32, count: u32, step: i64 },
    Load { d: u32, addr: u32, mem: Mem },
    Store { v: u32, addr: u32, mem: Mem },
    Jmp(Box<Edge>),
    JmpIf { c: u32, then: Box<Edge>, otherwise: Box<Edge> },
    /// A call of a function on the engine or native: each argument is its slot and the slot of its high word (`NONE` when it has none), likewise the result.
    Call { site: u32, args: Box<[(u32, u32)]>, ret: (u32, u32) },
    /// A call of the allocator (`malloc`, `free`, ...): the VM's own, run without a frame.
    Heap { which: super::HeapFn, args: Box<[u32]>, ret: u32 },
    Ret { src: u32, hi: u32 },
    /// `select` of boxed values.
    BSelect { d: u32, c: u32, a: u32, b: u32 },
    /// An op run by its dialect, as the first interpreter runs it, on the values it reads (errors, wide and boxed numbers, whatever the engine has no op for).
    Slow { site: u32 },
    /// Integers of 65 to 128 bits: each operand is its low and high slot.
    WConst { d: (u32, u32), v: u128 },
    WBin { op: Bin, d: (u32, u32), a: (u32, u32), b: (u32, u32), bits: u32 },
    WCmp { pred: Pred, d: u32, a: (u32, u32), b: (u32, u32), bits: u32 },
    /// A change of width between any two integers, at least one of them wide (`hi` is `NONE` for the narrow one).
    WCast { signed: bool, d: (u32, u32), s: (u32, u32), from: u32, to: u32 },
    WShift { op: Sh, d: (u32, u32), a: (u32, u32), by: u32, bits: u32 },
    WDiv { op: Dv, d: (u32, u32), a: (u32, u32), y: u128, bits: u32 },
    /// A float of `f16` or `bf16`: the operation in an `f64`, rounded to `kind`.
    FloatK { op: FBin, d: u32, a: u32, b: u32, kind: FloatKind },
    /// `extf` and `truncf` between floats of up to 64 bits.
    FRound { d: u32, s: u32, kind: FloatKind },
    /// `sitofp` and `uitofp` of an integer of up to 64 bits.
    IToF { signed: bool, d: u32, s: u32, bits: u32, kind: FloatKind },
}

/// An op the engine hands to its dialect: the slots it reads and writes.
struct SlowSite {
    op: OpId,
    block: u32,
    index: u32,
    operands: Vec<usize>,
    results: Vec<usize>,
}

/// A call site: the function it names, found the first time it runs.
struct Site {
    name: Arc<str>,
    callable: OnceLock<Arc<Callable>>,
    bc: OnceLock<Arc<Bc>>,
}

pub(super) struct Bc {
    ops: Vec<Op>,
    /// The words one frame takes.
    slots: usize,
    /// The parameters.
    params: Vec<Param>,
    /// What the result is, when there is one.
    ret: Option<Ty>,
    /// What each slot holds (a value handed to the first interpreter or to native code needs to know), and where the high word of a wide one is.
    ty: Vec<Ty>,
    hi: Vec<u32>,
    blocks: usize,
    /// The slots the function's own values take (the first ones; the wide ones' second words come after), and how many boxed registers it has.
    narrow: usize,
    nboxed: usize,
    slow: Vec<SlowSite>,
    /// Where each op is in the function: its block and its place in it (what a report of where memory was made names).
    origin: Vec<(u32, u32)>,
    sites: Vec<Site>,
    name: Arc<str>,
    unit: Arc<Unit>,
    func: OpId,
    code: Arc<code::FuncCode>,
}

/// The word `i` of the running frame (`r` is its first word; every slot an op names is inside the frame, which was sized when it was pushed).
#[inline(always)]
fn word_at(r: *mut i64, i: usize) -> i64 {
    // SAFETY: as above
    unsafe { *r.add(i) }
}

#[inline(always)]
fn set_word(r: *mut i64, i: usize, v: i64) {
    // SAFETY: as above
    unsafe { *r.add(i) = v }
}

/// One call on the engine's stack.
struct Frame {
    bc: *const Bc,
    /// The op to go on with when this frame is the top again.
    pc: usize,
    base: usize,
    /// Where this frame's boxed registers start.
    bbase: usize,
    /// The slots (in this frame's caller) the result goes to.
    ret: (u32, u32),
    back: Option<Box<Vec<u32>>>,
    hot: bool,
}

thread_local! {
    /// The functions being built, innermost last: a function that is asked for while it is being built is on a cycle.
    static BUILDING: std::cell::RefCell<Vec<FuncId>> = const { std::cell::RefCell::new(Vec::new()) };
}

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
        || !(name.starts_with("arith.") || name.starts_with("math.") || name.starts_with("ptr."))
        || name == "ptr.alloca"
    {
        return None;
    }
    let operands = data.operands.iter().map(|u| fc.slot(u.value)).collect::<Option<Vec<_>>>()?;
    let results = data.results.iter().map(|&(r, _)| fc.slot(r)).collect::<Option<Vec<_>>>()?;
    slow.push(SlowSite { op: instr.op, block: block as u32, index: index as u32, operands, results });
    Some(Op::Slow { site: (slow.len() - 1) as u32 })
}

/// The innermost frames of the engine's stack as the first interpreter's activations, for the report of where memory was made (see `capture_site`).
fn site_activations(frames: &[Frame]) -> Vec<super::Activation> {
    let from = frames.len().saturating_sub(8);
    frames[from..]
        .iter()
        .map(|f| {
            // SAFETY: a frame's `Bc` is alive while the frame is
            let bc = unsafe { &*f.bc };
            // (the call is the op before the one the frame goes on with)
            let (block, index) = bc.origin.get(f.pc.saturating_sub(1)).copied().unwrap_or((0, 0));
            super::Activation {
                name: bc.name.clone(),
                unit: bc.unit.clone(),
                func: bc.func,
                code: bc.code.clone(),
                base: 0,
                block: block as usize,
                pc: index as usize,
                back: None,
                hot: false,
                _allocas: None,
            }
        })
        .collect()
}

impl Vm {
    /// The engine's code for the function of `callable`, when it qualifies (built once).
    pub(super) fn bc_for(&self, callable: &Arc<Callable>) -> Option<Arc<Bc>> {
        let Callable::Ir { unit, op, id, sig, code, .. } = &**callable else {
            return None;
        };
        sig.as_ref()?;
        let fc = self.function_code(unit, *op, code).ok()?;
        if let Some(done) = fc.bc.get() {
            return done.clone();
        }
        // asked for while it is being built: it is on a cycle of calls (which is not a function this engine runs)
        if BUILDING.with(|b| b.borrow().contains(id)) {
            return None;
        }
        BUILDING.with(|b| b.borrow_mut().push(*id));
        let built = self.build_bc(unit, *op, *id, fc.clone());
        BUILDING.with(|b| {
            b.borrow_mut().pop();
        });
        fc.bc.get_or_init(|| built).clone()
    }

    fn build_bc(&self, unit: &Arc<Unit>, func: OpId, id: FuncId, fc: Arc<code::FuncCode>) -> Option<Arc<Bc>> {
        if fc.uses_stack {
            return None;
        }
        let module = &unit.module;
        let ctx = &unit.ctx;
        let own_name: Arc<str> = super::name_of(unit, func).into();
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
                            Callable::Ir { id: callee_id, sig: Some(_), .. } => {
                                if *callee_id != id {
                                    self.bc_for(&callable)?;
                                }
                            }
                            // the allocator, run by the VM itself
                            Callable::Extern { direct: Some(which), .. }
                                if matches!(
                                    which,
                                    super::HeapFn::Malloc
                                        | super::HeapFn::Free
                                        | super::HeapFn::Realloc
                                        | super::HeapFn::Calloc
                                        | super::HeapFn::AlignedAlloc
                                        | super::HeapFn::PosixMemalign
                                        | super::HeapFn::Memcpy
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
                    // anything else is the first interpreter's (a struct, an op of a dialect)
                    _ => return None,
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
    fn extra_op(
        unit: &Arc<Unit>,
        op: OpId,
        fc: &code::FuncCode,
        hi: &[u32],
        wconsts: &std::collections::HashMap<usize, u128>,
        _ty: &[Ty],
    ) -> Option<Op> {
        use crate::parser::ir::{attr::AttrValue, ids::ValueId};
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
                let pred = match code::attr_of(ctx, module, op, "predicate")? {
                    AttrValue::Id(id, _) => module.get_ident(*id).to_owned(),
                    AttrValue::Str(id, _) => module.get_string(*id).to_owned(),
                    _ => return None,
                };
                const NAMES: [(&str, Pred); 10] = [
                    ("eq", Pred::Eq),
                    ("ne", Pred::Ne),
                    ("slt", Pred::Slt),
                    ("sle", Pred::Sle),
                    ("sgt", Pred::Sgt),
                    ("sge", Pred::Sge),
                    ("ult", Pred::Ult),
                    ("ule", Pred::Ule),
                    ("ugt", Pred::Ugt),
                    ("uge", Pred::Uge),
                ];
                let pred = NAMES.iter().find(|(n, _)| *n == pred)?.1;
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

    pub(super) fn run_bc(&self, bc: &Arc<Bc>, args: &[Value]) -> Option<Result<Value, String>> {
        if self.inner.debugging.load(std::sync::atomic::Ordering::Relaxed) || self.inner.heap.checking() {
            return None;
        }
        if args.len() != bc.params.len() {
            return None;
        }
        // (an argument that is not the number its parameter is: the first interpreter reports that)
        for (v, p) in args.iter().zip(&bc.params) {
            words_of(v, p.ty)?;
        }
        Some(self.exec_bc(bc, args))
    }

    fn exec_bc(&self, top: &Arc<Bc>, args: &[Value]) -> Result<Value, String> {
        let max = self.inner.max_depth.load(std::sync::atomic::Ordering::Relaxed);
        let osr = self.inner.osr.read().expect("not poisoned").clone();
        let _current = heap::enter_native(&self.inner.heap);
        let mut regs: Vec<i64> = vec![0; top.slots.max(64)];
        let mut bregs: Vec<Value> = vec![Value::Int(0); top.nboxed];
        for (p, v) in top.params.iter().zip(args) {
            if p.ty == Ty::Boxed {
                bregs[p.hi as usize] = v.clone();
                continue;
            }
            let (lo, hi) = words_of(v, p.ty).unwrap_or((0, 0));
            regs[p.lo as usize] = lo;
            if p.hi != NONE {
                regs[p.hi as usize] = hi;
            }
        }
        let mut bbase = 0usize;
        let mut frames: Vec<Frame> = vec![Frame { bc: Arc::as_ptr(top), pc: 0, base: 0, bbase: 0, ret: (NONE, NONE), back: None, hot: false }];
        // SAFETY (the raw pointers below): a `Bc` outlives the run (the top one is held by the caller, the callees by the call sites of the ones that call
        // them), and `regs` is sized for every frame before one is pushed, so the word pointer is renewed whenever the vector may have moved
        let mut bc: &Bc = unsafe { &*frames[0].bc };
        let mut pc = 0usize;
        let mut base = 0usize;
        let mut r: *mut i64 = regs.as_mut_ptr();
        macro_rules! rd {
            ($i:expr) => {
                word_at(r, $i as usize)
            };
        }
        macro_rules! wr {
            ($i:expr, $v:expr) => {
                set_word(r, $i as usize, $v)
            };
        }
        macro_rules! rdw {
            ($p:expr) => {{
                let p: &(u32, u32) = $p;
                let high = if p.1 != NONE { rd!(p.1) as u64 as u128 } else { 0 };
                (high << 64) | (rd!(p.0) as u64 as u128)
            }};
        }
        macro_rules! wrw {
            ($p:expr, $v:expr) => {{
                let p: &(u32, u32) = $p;
                let v: u128 = $v;
                if p.1 != NONE {
                    wr!(p.0, v as u64 as i64);
                    wr!(p.1, (v >> 64) as u64 as i64);
                } else {
                    wr!(p.0, v as u64 as i64);
                }
            }};
        }
        // a value that comes back from a call goes to the slots the call named
        macro_rules! deliver {
            ($ret:expr, $value:expr, $ty:expr) => {{
                let ret: (u32, u32) = $ret;
                if ret.0 != NONE {
                    match $ty {
                        Some(Ty::Boxed) => bregs[bbase + ret.1 as usize] = $value,
                        Some(t) => {
                            let (lo, hi) = words_of(&$value, t).unwrap_or((0, 0));
                            wr!(ret.0, lo);
                            if ret.1 != NONE {
                                wr!(ret.1, hi);
                            }
                        }
                        None => {}
                    }
                }
            }};
        }
        macro_rules! fail {
            ($e:expr) => {{
                let mut e: String = $e;
                // where it happened, while the frames are still there (as the first interpreter records it)
                frames.last_mut().expect("running").pc = pc;
                self.bc_record(&e, &frames, &regs, &bregs);
                // the error goes out through each caller, which puts its name in front (the outermost is named by `interpret`)
                while frames.len() > 1 {
                    let f = frames.pop().expect("more than one");
                    // SAFETY: a frame's `Bc` is alive
                    e = format!("{}: {e}", unsafe { &*f.bc }.name);
                }
                return Err(e);
            }};
        }
        // the edge `e` is taken: the arguments move, the entry is counted, and a loop that runs hot may go native
        macro_rules! take {
            ($e:expr) => {{
                let e: &Edge = $e;
                if e.moves.is_empty() {
                } else if !e.parallel {
                    for &(from, to) in &e.moves {
                        wr!(to, rd!(from));
                    }
                } else {
                    let held: SmallVec<[i64; 4]> = e.moves.iter().map(|&(from, _)| rd!(from)).collect();
                    for (&(_, to), v) in e.moves.iter().zip(held) {
                        wr!(to, v);
                    }
                }
                if !e.bmoves.is_empty() {
                    let held: SmallVec<[Value; 2]> = e.bmoves.iter().map(|&(from, _)| bregs[bbase + from as usize].clone()).collect();
                    for (&(_, to), v) in e.bmoves.iter().zip(held) {
                        bregs[bbase + to as usize] = v;
                    }
                }
                bc.code.note_entry(e.block as usize);
                pc = e.pc as usize;
                if e.back {
                    if let Some(hook) = &osr {
                        let frame = frames.last_mut().expect("running");
                        let words = unsafe { std::slice::from_raw_parts(r, bc.slots) };
                        if let Some(done) = self.bc_osr(&**hook, bc, &mut frame.back, &mut frame.hot, words, &bregs[bbase..], e.block as usize) {
                            match done {
                                Err(e) => fail!(e),
                                Ok(value) => {
                                    // the function returns what native code returned
                                    let ret_ty = bc.ret;
                                    let finished = frames.pop().expect("running");
                                    regs.truncate(finished.base);
                                    bregs.truncate(finished.bbase);
                                    if frames.is_empty() {
                                        return Ok(value);
                                    }
                                    let caller = frames.last().expect("a caller");
                                    // SAFETY: the caller's `Bc` is alive
                                    bc = unsafe { &*caller.bc };
                                    pc = caller.pc;
                                    base = caller.base;
                                    bbase = caller.bbase;
                                    r = unsafe { regs.as_mut_ptr().add(base) };
                                    deliver!(finished.ret, value, ret_ty);
                                    continue;
                                }
                            }
                        }
                    }
                }
            }};
        }
        loop {
            // SAFETY: a block ends in a jump or a return, so `pc` is always an op
            let op = unsafe { bc.ops.get_unchecked(pc) };
            pc += 1;
            match op {
                Op::Const { d, v } => wr!(*d, *v),
                Op::Add { d, a, b, m } => wr!(*d, (rd!(*a) as u64).wrapping_add(rd!(*b) as u64) as i64 & *m as i64),
                Op::Sub { d, a, b, m } => wr!(*d, (rd!(*a) as u64).wrapping_sub(rd!(*b) as u64) as i64 & *m as i64),
                Op::Mul { d, a, b, m } => wr!(*d, (rd!(*a) as u64).wrapping_mul(rd!(*b) as u64) as i64 & *m as i64),
                Op::And { d, a, b } => wr!(*d, rd!(*a) & rd!(*b)),
                Op::Or { d, a, b } => wr!(*d, rd!(*a) | rd!(*b)),
                Op::Xor { d, a, b } => wr!(*d, rd!(*a) ^ rd!(*b)),
                Op::Cmp { pred, d, a, b, bits } => {
                    let (x, y) = (rd!(*a), rd!(*b));
                    let m = mask(*bits);
                    let (ux, uy) = (x as u64 & m, y as u64 & m);
                    let t = match pred {
                        Pred::Eq => ux == uy,
                        Pred::Ne => ux != uy,
                        Pred::Slt => sext(x, *bits) < sext(y, *bits),
                        Pred::Sle => sext(x, *bits) <= sext(y, *bits),
                        Pred::Sgt => sext(x, *bits) > sext(y, *bits),
                        Pred::Sge => sext(x, *bits) >= sext(y, *bits),
                        Pred::Ult => ux < uy,
                        Pred::Ule => ux <= uy,
                        Pred::Ugt => ux > uy,
                        Pred::Uge => ux >= uy,
                    };
                    wr!(*d, t as i64);
                }
                Op::FCmp { pred, d, a, b } => {
                    let t = pred.test(f64::from_bits(rd!(*a) as u64), f64::from_bits(rd!(*b) as u64));
                    wr!(*d, t as i64);
                }
                Op::Cast { signed, d, s, from, to } => {
                    let x = rd!(*s);
                    let wide = if *signed { sext(x, *from) as u64 } else { x as u64 & mask(*from) };
                    wr!(*d, (wide & mask(*to)) as i64);
                }
                Op::Select { d, c, a, b } => {
                    let v = if rd!(*c) & 1 != 0 { rd!(*a) } else { rd!(*b) };
                    wr!(*d, v);
                }
                Op::BSelect { d, c, a, b } => {
                    let v = bregs[bbase + if rd!(*c) & 1 != 0 { *a } else { *b } as usize].clone();
                    bregs[bbase + *d as usize] = v;
                }
                Op::Slow { site } => {
                    let s = &bc.slow[*site as usize];
                    let instr = &bc.code.blocks[s.block as usize].instrs[s.index as usize];
                    let Some(dialect) = &instr.dialect else {
                        fail!(format!("`{}` belongs to no dialect", instr.name));
                    };
                    // the op runs on the values it reads, in a register file of the first interpreter's kind
                    let mut tmp: Vec<Value> = vec![Value::Int(0); bc.narrow];
                    for &slot in &s.operands {
                        tmp[slot] = match bc.ty[slot] {
                            Ty::Boxed => bregs[bbase + bc.hi[slot] as usize].clone(),
                            t => value_from(rd!(slot), if bc.hi[slot] != NONE { rd!(bc.hi[slot]) } else { 0 }, t),
                        };
                    }
                    let done = {
                        let mut frame = super::VmFrame {
                            vm: self,
                            ctx: &bc.unit.ctx,
                            module: &bc.unit.module,
                            regs: &mut tmp[..],
                            value_base: bc.code.value_base(),
                            name: &instr.name,
                            unit: &bc.unit,
                            func: bc.func,
                            code: &bc.code,
                            function: &bc.name,
                        };
                        dialect.vm_exec(&mut frame, s.op)
                    };
                    match done {
                        Err(e) => fail!(e),
                        Ok(Some(super::Flow::Next)) => {}
                        Ok(_) => fail!(format!("`{}` has no interpretation in dialect `{}`", instr.name, dialect.name())),
                    }
                    for &slot in &s.results {
                        let v = std::mem::replace(&mut tmp[slot], Value::Int(0));
                        match bc.ty[slot] {
                            Ty::Boxed => bregs[bbase + bc.hi[slot] as usize] = v,
                            t => match words_of(&v, t) {
                                Some((lo, hi)) => {
                                    wr!(slot, lo);
                                    if bc.hi[slot] != NONE {
                                        wr!(bc.hi[slot], hi);
                                    }
                                }
                                None => fail!(format!("`{}` made a value of another kind than its type", instr.name)),
                            },
                        }
                    }
                }
                Op::Shift { op, d, a, by, bits } => {
                    let x = rd!(*a);
                    let ux = x as u64 & mask(*bits);
                    let r = match op {
                        Sh::Left => ux << by,
                        Sh::RightLogical => ux >> by,
                        Sh::RightArith => (sext(x, *bits) >> by) as u64,
                    } & mask(*bits);
                    wr!(*d, r as i64);
                }
                Op::Div { op, d, a, y, bits } => {
                    let x = rd!(*a);
                    let (ux, uy) = (x as u64 & mask(*bits), *y as u64 & mask(*bits));
                    let r = match op {
                        Dv::UDiv => ux / uy,
                        Dv::URem => ux % uy,
                        Dv::SDiv => (sext(x, *bits) / sext(*y, *bits)) as u64,
                        Dv::SRem => (sext(x, *bits) % sext(*y, *bits)) as u64,
                    } & mask(*bits);
                    wr!(*d, r as i64);
                }
                Op::Float { op, d, a, b, single } => {
                    let (x, y) = (f64::from_bits(rd!(*a) as u64), f64::from_bits(rd!(*b) as u64));
                    let v = match op {
                        FBin::Add => x + y,
                        FBin::Sub => x - y,
                        FBin::Mul => x * y,
                        FBin::Div => x / y,
                    };
                    wr!(*d, (if *single { v as f32 as f64 } else { v }).to_bits() as i64);
                }
                Op::Offset { d, base: b, count, step } => wr!(*d, rd!(*b).wrapping_add(rd!(*count).wrapping_mul(*step))),
                Op::Load { d, addr, mem } => {
                    let at = rd!(*addr) as u64 as usize;
                    // SAFETY: the program's pointer, as in the first interpreter's `ptr.load`
                    let v = unsafe {
                        match mem {
                            Mem::Int(1) => (at as *const u8).read_unaligned() as i64,
                            Mem::Int(2) => (at as *const u16).read_unaligned() as i64,
                            Mem::Int(4) => (at as *const u32).read_unaligned() as i64,
                            Mem::Int(_) => (at as *const u64).read_unaligned() as i64,
                            Mem::F32 => ((at as *const f32).read_unaligned() as f64).to_bits() as i64,
                            Mem::F64 => (at as *const f64).read_unaligned().to_bits() as i64,
                        }
                    };
                    wr!(*d, v);
                }
                Op::Store { v, addr, mem } => {
                    let at = rd!(*addr) as u64 as usize;
                    let n = rd!(*v);
                    // SAFETY: as for the load
                    unsafe {
                        match mem {
                            Mem::Int(1) => (at as *mut u8).write_unaligned(n as u8),
                            Mem::Int(2) => (at as *mut u16).write_unaligned(n as u16),
                            Mem::Int(4) => (at as *mut u32).write_unaligned(n as u32),
                            Mem::Int(_) => (at as *mut u64).write_unaligned(n as u64),
                            Mem::F32 => (at as *mut f32).write_unaligned(f64::from_bits(n as u64) as f32),
                            Mem::F64 => (at as *mut f64).write_unaligned(f64::from_bits(n as u64)),
                        }
                    }
                }
                Op::Jmp(e) => take!(e),
                Op::JmpIf { c, then, otherwise } => {
                    let e: &Edge = if rd!(*c) != 0 { then } else { otherwise };
                    take!(e)
                }
                Op::Call { site, args, ret } => {
                    let s = &bc.sites[*site as usize];
                    let callable = s.callable.get().expect("set when built");
                    let Callable::Ir { unit, op: fop, id, sig, stub, code: fcode, .. } = &**callable else {
                        fail!("a call of something that is not a function".into());
                    };
                    let entry = self.entry_of(*id);
                    if entry == *stub || entry <= IN_VM {
                        if self.inner.profiling.load(std::sync::atomic::Ordering::Relaxed) {
                            let values: Vec<Value> = args
                                .iter()
                                .zip(s.bc.get().map_or(&[][..], |c| &c.params[..]))
                                .map(|(&(lo, hi), p)| match p.ty {
                                    Ty::Boxed => bregs[bbase + hi as usize].clone(),
                                    t => value_from(rd!(lo), if hi != NONE { rd!(hi) } else { 0 }, t),
                                })
                                .collect();
                            self.note_args(*id, &values);
                        }
                        self.note_interpreted(&s.name, unit, *fop, fcode);
                        if frames.len() >= max {
                            fail!(format!("calls nested deeper than {max}"));
                        }
                        // (the site keeps the callee: it is not cloned for a call)
                        let callee: &Bc = match s.bc.get() {
                            Some(c) => &**c,
                            None => match self.bc_for(callable) {
                                Some(c) => {
                                    let _ = s.bc.set(c);
                                    &**s.bc.get().expect("just set")
                                }
                                None => fail!(format!("`{}` cannot run here", s.name)),
                            },
                        };
                        let new_base = base + bc.slots;
                        let need = new_base + callee.slots;
                        if regs.len() < need {
                            let grown = need.max(regs.len() * 2);
                            regs.resize(grown, 0);
                        }
                        let new_bbase = bbase + bc.nboxed;
                        if callee.nboxed > 0 || bc.nboxed > 0 {
                            bregs.resize(new_bbase + callee.nboxed, Value::Int(0));
                        }
                        // (the vector may have moved)
                        let caller_r = unsafe { regs.as_mut_ptr().add(base) };
                        let callee_r = unsafe { regs.as_mut_ptr().add(new_base) };
                        for (&(lo, hi), p) in args.iter().zip(&callee.params) {
                            if p.ty == Ty::Boxed {
                                bregs[new_bbase + p.hi as usize] = bregs[bbase + hi as usize].clone();
                                continue;
                            }
                            unsafe {
                                *callee_r.add(p.lo as usize) = *caller_r.add(lo as usize);
                                if p.hi != NONE {
                                    *callee_r.add(p.hi as usize) = *caller_r.add(hi as usize);
                                }
                            }
                        }
                        frames.last_mut().expect("running").pc = pc;
                        frames.push(Frame { bc: callee as *const Bc, pc: 0, base: new_base, bbase: new_bbase, ret: *ret, back: None, hot: false });
                        bc = callee;
                        base = new_base;
                        bbase = new_bbase;
                        r = callee_r;
                        pc = 0;
                    } else {
                        // native code (the JIT's) has the function now: it is called with values
                        let Some(sig) = sig.as_ref() else {
                            fail!(format!("{}: native code needs a signature of integers, floats and pointers", s.name));
                        };
                        let values: Vec<Value> = args
                            .iter()
                            .zip(&sig.params)
                            .map(|(&(lo, hi), k)| {
                                let ty = match k {
                                    super::ffi::Kind::F32 | super::ffi::Kind::F64 => Ty::Float,
                                    super::ffi::Kind::F80 | super::ffi::Kind::F128 => Ty::Boxed,
                                    super::ffi::Kind::Int { bits, .. } if *bits > 128 => Ty::Boxed,
                                    super::ffi::Kind::Int { bits, .. } if *bits > 64 => Ty::Wide(*bits),
                                    _ => Ty::Int,
                                };
                                match ty {
                                    Ty::Boxed => bregs[bbase + hi as usize].clone(),
                                    t => value_from(rd!(lo), if hi != NONE { rd!(hi) } else { 0 }, t),
                                }
                            })
                            .collect();
                        let _ = super::take_error();
                        let result = self.native_call(&s.name, entry, sig, &values);
                        let result = match super::take_error() {
                            Some(error) => Err(error),
                            None => result,
                        };
                        match result {
                            Err(e) => fail!(e),
                            Ok(v) => {
                                let ty = match &v {
                                    Value::Float(_) => Ty::Float,
                                    Value::BigFloat(_) => Ty::Boxed,
                                    Value::Wide(n) if n.significant_bits() > 128 || ret.1 == NONE => Ty::Boxed,
                                    Value::Wide(_) => Ty::Wide(128),
                                    _ => Ty::Int,
                                };
                                // (what the call's slots say it is: a wide value of a boxed type stays a value)
                                let ty = if ret.0 != NONE && bc.ty[ret.0 as usize] == Ty::Boxed { Ty::Boxed } else { ty };
                                deliver!(*ret, v, Some(ty));
                            }
                        }
                    }
                }
                Op::Heap { which, args, ret } => {
                    let values: SmallVec<[Value; 4]> = args.iter().map(|&a| Value::Int(rd!(a))).collect();
                    // the place a block is made, for the report of what is never freed
                    let tracking = self.inner.heap.tracking_sites();
                    if tracking {
                        frames.last_mut().expect("running").pc = pc;
                        let acts = site_activations(&frames);
                        heap::set_site(super::backtrace::Backtrace::capture_site(&acts));
                    }
                    let result = self.heap_direct(*which, &values);
                    if tracking {
                        heap::clear_site();
                    }
                    match result {
                        Err(e) => fail!(e),
                        Ok(v) => {
                            if *ret != NONE {
                                wr!(*ret, words_of(&v, Ty::Int).map_or(0, |w| w.0));
                            }
                        }
                    }
                }
                Op::Ret { src, hi } => {
                    let ret_ty = bc.ret;
                    // what is returned, as a value when it is a boxed one
                    let boxed = if ret_ty == Some(Ty::Boxed) { Some(bregs[bbase + *hi as usize].clone()) } else { None };
                    let word = if *src == NONE || boxed.is_some() { (0, 0) } else { (rd!(*src), if *hi != NONE { rd!(*hi) } else { 0 }) };
                    let finished = frames.pop().expect("running");
                    if frames.is_empty() {
                        return Ok(match (boxed, ret_ty) {
                            (Some(v), _) => v,
                            (None, Some(t)) => value_from(word.0, word.1, t),
                            (None, None) => Value::Int(0),
                        });
                    }
                    if finished.bbase < bregs.len() {
                        bregs.truncate(finished.bbase);
                    }
                    let caller = frames.last().expect("a caller");
                    // SAFETY: the caller's `Bc` is alive
                    bc = unsafe { &*caller.bc };
                    pc = caller.pc;
                    base = caller.base;
                    bbase = caller.bbase;
                    r = unsafe { regs.as_mut_ptr().add(base) };
                    match boxed {
                        Some(v) => deliver!(finished.ret, v, Some(Ty::Boxed)),
                        None => {
                            if finished.ret.0 != NONE {
                                wr!(finished.ret.0, word.0);
                                if finished.ret.1 != NONE {
                                    wr!(finished.ret.1, word.1);
                                }
                            }
                        }
                    }
                }
                Op::WConst { d, v } => {
                    wr!(d.0, *v as u64 as i64);
                    wr!(d.1, (*v >> 64) as u64 as i64);
                }
                Op::WBin { op, d, a, b, bits } => {
                    let (x, y) = (rdw!(a), rdw!(b));
                    let m = mask128(*bits);
                    let v = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                    } & m;
                    wrw!(d, v);
                }
                Op::WCmp { pred, d, a, b, bits } => {
                    let m = mask128(*bits);
                    let (x, y) = (rdw!(a) & m, rdw!(b) & m);
                    let t = match pred {
                        Pred::Eq => x == y,
                        Pred::Ne => x != y,
                        Pred::Slt => sext128(x, *bits) < sext128(y, *bits),
                        Pred::Sle => sext128(x, *bits) <= sext128(y, *bits),
                        Pred::Sgt => sext128(x, *bits) > sext128(y, *bits),
                        Pred::Sge => sext128(x, *bits) >= sext128(y, *bits),
                        Pred::Ult => x < y,
                        Pred::Ule => x <= y,
                        Pred::Ugt => x > y,
                        Pred::Uge => x >= y,
                    };
                    wr!(*d, t as i64);
                }
                Op::WCast { signed, d, s, from, to } => {
                    let pattern = rdw!(s) & mask128(*from);
                    let wide = if *signed { sext128(pattern, *from) as u128 } else { pattern };
                    wrw!(d, wide & mask128(*to));
                }
                Op::WShift { op, d, a, by, bits } => {
                    let x = rdw!(a) & mask128(*bits);
                    let v = match op {
                        Sh::Left => x << by,
                        Sh::RightLogical => x >> by,
                        Sh::RightArith => (sext128(x, *bits) >> by) as u128,
                    } & mask128(*bits);
                    wrw!(d, v);
                }
                Op::WDiv { op, d, a, y, bits } => {
                    let x = rdw!(a) & mask128(*bits);
                    let v = match op {
                        Dv::UDiv => x / *y,
                        Dv::URem => x % *y,
                        Dv::SDiv => (sext128(x, *bits) / sext128(*y, *bits)) as u128,
                        Dv::SRem => (sext128(x, *bits) % sext128(*y, *bits)) as u128,
                    } & mask128(*bits);
                    wrw!(d, v);
                }
                Op::FloatK { op, d, a, b, kind } => {
                    let (x, y) = (f64::from_bits(rd!(*a) as u64), f64::from_bits(rd!(*b) as u64));
                    let v = match op {
                        FBin::Add => x + y,
                        FBin::Sub => x - y,
                        FBin::Mul => x * y,
                        FBin::Div => x / y,
                    };
                    wr!(*d, super::num::round(*kind, v).to_bits() as i64);
                }
                Op::FRound { d, s, kind } => {
                    let x = f64::from_bits(rd!(*s) as u64);
                    wr!(*d, super::num::round(*kind, x).to_bits() as i64);
                }
                Op::IToF { signed, d, s, bits, kind } => {
                    let x = rd!(*s);
                    let v = if *signed {
                        let n = sext(x, *bits);
                        if matches!(kind, FloatKind::F32) { n as f32 as f64 } else { n as f64 }
                    } else {
                        let n = x as u64 & mask(*bits);
                        if matches!(kind, FloatKind::F32) { n as f32 as f64 } else { n as f64 }
                    };
                    wr!(*d, super::num::round(*kind, v).to_bits() as i64);
                }
            }
        }
    }

    /// The error is recorded as the first interpreter records one: the frames from where it happened out, with what they read.
    fn bc_record(&self, error: &str, frames: &[Frame], regs: &[i64], bregs: &[Value]) {
        let mut acts: Vec<super::Activation> = Vec::new();
        let mut values: Vec<Value> = Vec::new();
        for f in frames {
            // SAFETY: a frame's `Bc` is alive while the frame is
            let bc = unsafe { &*f.bc };
            let at = values.len();
            for slot in 0..bc.narrow {
                values.push(match bc.ty[slot] {
                    Ty::Boxed => bregs.get(f.bbase + bc.hi[slot] as usize).cloned().unwrap_or(Value::Int(0)),
                    t => {
                        let hi = if bc.hi[slot] != NONE { regs[f.base + bc.hi[slot] as usize] } else { 0 };
                        value_from(regs[f.base + slot], hi, t)
                    }
                });
            }
            // (the op that was running is the one before the one the frame goes on with)
            let (block, index) = bc.origin.get(f.pc.saturating_sub(1)).copied().unwrap_or((0, 0));
            acts.push(super::Activation {
                name: bc.name.clone(),
                unit: bc.unit.clone(),
                func: bc.func,
                code: bc.code.clone(),
                base: at,
                block: block as usize,
                pc: index as usize,
                back: None,
                hot: false,
                _allocas: None,
            });
        }
        super::backtrace::record(error, super::backtrace::Backtrace::capture(&acts, &values));
    }

    /// A branch back to the loop header block `to` of `bc`'s running frame: counted; once the loop is hot, native code may continue the function from it (see
    /// [`Vm::osr_continue`], which this follows).
    fn bc_osr(
        &self,
        hook: &dyn osr::OsrHook,
        bc: &Bc,
        back: &mut Option<Box<Vec<u32>>>,
        hot: &mut bool,
        words: &[i64],
        boxed: &[Value],
        to: usize,
    ) -> Option<Result<Value, String>> {
        let counts = back.get_or_insert_with(Default::default);
        if counts.len() < bc.blocks {
            counts.resize(bc.blocks, 0);
        }
        counts[to] += 1;
        let (count, threshold) = (counts[to], hook.threshold());
        if !*hot && (count < threshold || (count - threshold) % 256 != 0) {
            return None;
        }
        let Some(plan) = bc.code.osr_plan(&bc.unit.module, bc.func, to, true) else {
            if count >= threshold {
                *hot = true;
            }
            return None;
        };
        let site = osr::OsrSite {
            unit: osr::OsrUnit(bc.unit.clone()),
            function: &bc.name,
            func: bc.func,
            header: to,
            count,
        };
        let entry = hook.back_edge(&site)?;
        let wanted = entry.inputs.as_ref().unwrap_or(&plan.inputs);
        let values: Option<Vec<Value>> = wanted
            .iter()
            .map(|v| {
                bc.code.slot(*v).map(|s| match bc.ty[s] {
                    Ty::Boxed => boxed[bc.hi[s] as usize].clone(),
                    t => {
                        let hi = if bc.hi[s] != NONE { words[bc.hi[s] as usize] } else { 0 };
                        value_from(words[s], hi, t)
                    }
                })
            })
            .collect();
        let values = values?;
        let _ = super::take_error();
        let result = self.native_call(&bc.name, entry.address, &entry.sig, &values);
        if result.is_err() {
            super::backtrace::continued_in_native();
        }
        Some(match super::take_error() {
            Some(error) => Err(error),
            None => result,
        })
    }
}


impl Vm {
    /// Whether the function `name` runs on the other interpreter (see the module's rules): for tests and for tools that show what runs where.
    pub fn runs_on_bytecode(&self, name: &str) -> bool {
        self.inner.functions.get(name).map(|c| c.clone()).is_some_and(|c| self.bc_for(&c).is_some())
    }
}
