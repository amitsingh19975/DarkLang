//! A function ready to interpret: the work that does not change between runs is done once. Each op knows its dialect and its name, each value
//! of the function is a slot of a flat register file, and each block is an index. The interpreter then does no hashing and no lookups.

use dark_lang_adt::arena::ArenaKey;

use smallvec::SmallVec;

use super::{
    Value,
    num::{self, mask, sext},
};
use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dialect::{op_id::DialectOpId, reg::ArcDialect},
    ids::{BlockId, OpId, ValueId},
    module::Module,
    types::{FloatKind, Type},
};

/// One op of a block.
pub struct Instr {
    pub op: OpId,
    pub op_id: DialectOpId,
    /// `None` when the op belongs to no dialect (an error only when the op runs).
    pub dialect: Option<ArcDialect>,
    pub name: &'static str,
    /// The op as a few machine instructions when it is a plain scalar integer op (`None`: the dialect runs it).
    pub fast: Option<Fast>,
}

#[derive(Clone, Copy)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
}

/// A float comparison: the six orders, each ordered (false when a side is not a number) or unordered (true then), and the two tests for a number.
#[derive(Clone, Copy)]
pub enum FPred {
    False,
    True,
    Ord,
    Uno,
    /// `(kind, unordered_is_true)`: 0 eq, 1 gt, 2 ge, 3 lt, 4 le, 5 ne
    Cmp(u8, bool),
}

impl FPred {
    pub fn parse(name: &str) -> Option<FPred> {
        Some(match name {
            "false" => FPred::False,
            "true" => FPred::True,
            "ord" => FPred::Ord,
            "uno" => FPred::Uno,
            _ => {
                let unordered = name.starts_with('u');
                let kind = match name.get(1..)? {
                    "eq" => 0,
                    "gt" => 1,
                    "ge" => 2,
                    "lt" => 3,
                    "le" => 4,
                    "ne" => 5,
                    _ => return None,
                };
                if !name.starts_with('o') && !unordered {
                    return None;
                }
                FPred::Cmp(kind, unordered)
            }
        })
    }

    #[inline]
    pub fn test(self, x: f64, y: f64) -> bool {
        let nan = x.is_nan() || y.is_nan();
        match self {
            FPred::False => false,
            FPred::True => true,
            FPred::Ord => !nan,
            FPred::Uno => nan,
            FPred::Cmp(kind, unordered) => {
                if nan {
                    return unordered;
                }
                match kind {
                    0 => x == y,
                    1 => x > y,
                    2 => x >= y,
                    3 => x < y,
                    4 => x <= y,
                    _ => x != y,
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub enum Pred {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl Pred {
    /// The comparison of two integers, given as unsigned patterns (`u`) and as signed values (`s`), whatever width they have.
    #[inline(always)]
    pub fn test<U: Ord, S: Ord>(self, ux: U, uy: U, sx: S, sy: S) -> bool {
        match self {
            Pred::Eq => ux == uy,
            Pred::Ne => ux != uy,
            Pred::Slt => sx < sy,
            Pred::Sle => sx <= sy,
            Pred::Sgt => sx > sy,
            Pred::Sge => sx >= sy,
            Pred::Ult => ux < uy,
            Pred::Ule => ux <= uy,
            Pred::Ugt => ux > uy,
            Pred::Uge => ux >= uy,
        }
    }
}

/// How a scalar sits in memory.
#[derive(Clone, Copy)]
pub enum Mem {
    /// An integer of `bytes` bytes (8, 16, 32 or 64 bits), read zero extended.
    Int(u8),
    F32,
    F64,
}

#[derive(Clone, Copy)]
pub enum FBin {
    Add,
    Sub,
    Mul,
    Div,
}

/// Moves of a branch: `(source slot, slot of the block argument)`.
type Moves = SmallVec<[(usize, usize); 4]>;

/// The ops that dominate loops, with their operands already resolved to slots: scalar integers of up to 64 bits, constants, compares, branches and
/// returns. They do what the dialect would do and skip its generality (operand vectors, type queries, attribute lookups).
pub enum Fast {
    Const {
        dst: usize,
        value: Value,
    },
    Bin {
        op: Bin,
        a: usize,
        b: usize,
        dst: usize,
        bits: u32,
    },
    Cmp {
        pred: Pred,
        a: usize,
        b: usize,
        dst: usize,
        bits: u32,
    },
    Br {
        to: usize,
        moves: Moves,
    },
    CondBr {
        cond: usize,
        then: (usize, Moves),
        otherwise: (usize, Moves),
    },
    Ret {
        src: Option<usize>,
    },
    /// A call of an IR function by name; the callee is looked up the first time and kept.
    Call {
        callee: std::sync::Arc<str>,
        args: Vec<usize>,
        /// The slot of the call's result, when it has one.
        result: Option<usize>,
        cache: std::sync::Arc<std::sync::OnceLock<std::sync::Arc<super::Callable>>>,
    },
    Load {
        addr: usize,
        dst: usize,
        mem: Mem,
    },
    Store {
        value: usize,
        addr: usize,
        mem: Mem,
    },
    Offset {
        base: usize,
        count: usize,
        step: i64,
        dst: usize,
    },
    Float {
        op: FBin,
        a: usize,
        b: usize,
        dst: usize,
        single: bool,
    },
    /// `index_cast`, `extsi` (`signed`), `extui` and `trunci`: the value in `from` bits, made `to` bits wide.
    Cast {
        signed: bool,
        src: usize,
        dst: usize,
        from: u32,
        to: u32,
    },
    Select {
        cond: usize,
        a: usize,
        b: usize,
        dst: usize,
    },
    Shift {
        op: Sh,
        a: usize,
        b: usize,
        dst: usize,
        bits: u32,
    },
    Div {
        op: Dv,
        a: usize,
        b: usize,
        dst: usize,
        bits: u32,
    },
    /// `arith.cmpf` of floats of up to 64 bits.
    FCmp {
        pred: FPred,
        a: usize,
        b: usize,
        dst: usize,
    },
    /// `struct.extract` and `array.extract`: the field that is `at`, found when the code was built.
    Extract {
        src: usize,
        at: usize,
        dst: usize,
    },
    /// A struct of scalars read from memory: each field's offset and how it sits.
    LoadStruct {
        addr: usize,
        dst: usize,
        fields: Vec<(usize, Mem)>,
    },
    StoreStruct {
        value: usize,
        addr: usize,
        fields: Vec<(usize, Mem)>,
    },
    /// `struct.make` and `array.make`.
    Make {
        fields: Vec<usize>,
        dst: usize,
    },
}

#[derive(Clone, Copy)]
pub enum Sh {
    Left,
    RightLogical,
    RightArith,
}

#[derive(Clone, Copy)]
pub enum Dv {
    SDiv,
    UDiv,
    SRem,
    URem,
}

/// What a fast op did to the flow.
pub enum Step {
    Next,
    Jump(usize),
    Return(Option<Value>),
    /// The op is a [`Fast::Call`]: the interpreter does it.
    Call,
}

impl Fast {
    /// Runs the op on the registers of its function; `None` when a value is not what was assumed (the dialect then runs the op and reports it).
    #[inline]
    pub fn run(&self, regs: &mut [Value]) -> Option<Step> {
        match self {
            Fast::Const { dst, value } => {
                regs[*dst] = value.clone();
                Some(Step::Next)
            }
            Fast::Bin {
                op,
                a,
                b,
                dst,
                bits,
            } => {
                let (Value::Int(x), Value::Int(y)) = (&regs[*a], &regs[*b]) else {
                    return None;
                };
                let (x, y) = (*x as u64 & mask(*bits), *y as u64 & mask(*bits));
                let r = match op {
                    Bin::Add => x.wrapping_add(y),
                    Bin::Sub => x.wrapping_sub(y),
                    Bin::Mul => x.wrapping_mul(y),
                    Bin::And => x & y,
                    Bin::Or => x | y,
                    Bin::Xor => x ^ y,
                } & mask(*bits);
                put_int(&mut regs[*dst], r as i64);
                Some(Step::Next)
            }
            Fast::Cmp {
                pred,
                a,
                b,
                dst,
                bits,
            } => {
                let (Value::Int(x), Value::Int(y)) = (&regs[*a], &regs[*b]) else {
                    return None;
                };
                let (ux, uy) = (*x as u64 & mask(*bits), *y as u64 & mask(*bits));
                let (sx, sy) = (sext(*x, *bits), sext(*y, *bits));
                let r = pred.test(ux, uy, sx, sy);
                put_int(&mut regs[*dst], r as i64);
                Some(Step::Next)
            }
            Fast::Br { to, moves } => {
                shuffle(regs, moves);
                Some(Step::Jump(*to))
            }
            Fast::CondBr {
                cond,
                then,
                otherwise,
            } => {
                let Value::Int(c) = &regs[*cond] else {
                    return None;
                };
                let (to, moves) = if *c != 0 { then } else { otherwise };
                shuffle(regs, moves);
                Some(Step::Jump(*to))
            }
            Fast::Ret { src } => Some(Step::Return(src.map(|s| regs[s].clone()))),
            Fast::Call { .. } => Some(Step::Call),
            Fast::Load { addr, dst, mem } => {
                // memory checking looks at every access: the dialect's own load and store do it
                if super::heap::active() {
                    return None;
                }
                let Value::Int(at) = &regs[*addr] else {
                    return None;
                };
                let at = *at as u64 as usize;
                // SAFETY: the program's pointer, as in the dialect's `llvm.load`
                match unsafe { read_mem(at, *mem) } {
                    Value::Int(n) => put_int(&mut regs[*dst], n),
                    Value::Float(f) => put_float(&mut regs[*dst], f),
                    other => regs[*dst] = other,
                }
                Some(Step::Next)
            }
            Fast::Store { value, addr, mem } => {
                // memory checking looks at every access: the dialect's own load and store do it
                if super::heap::active() {
                    return None;
                }
                let Value::Int(at) = &regs[*addr] else {
                    return None;
                };
                let at = *at as u64 as usize;
                // SAFETY: as for the load
                unsafe {
                    match (mem, &regs[*value]) {
                        (Mem::Int(1), Value::Int(n)) => (at as *mut u8).write_unaligned(*n as u8),
                        (Mem::Int(2), Value::Int(n)) => (at as *mut u16).write_unaligned(*n as u16),
                        (Mem::Int(4), Value::Int(n)) => (at as *mut u32).write_unaligned(*n as u32),
                        (Mem::Int(_), Value::Int(n)) => (at as *mut u64).write_unaligned(*n as u64),
                        (Mem::F32, Value::Float(f)) => (at as *mut f32).write_unaligned(*f as f32),
                        (Mem::F64, Value::Float(f)) => (at as *mut f64).write_unaligned(*f),
                        _ => return None,
                    }
                }
                Some(Step::Next)
            }
            Fast::Offset {
                base,
                count,
                step,
                dst,
            } => {
                let (Value::Int(b), Value::Int(c)) = (&regs[*base], &regs[*count]) else {
                    return None;
                };
                let r = b.wrapping_add(c.wrapping_mul(*step));
                put_int(&mut regs[*dst], r);
                Some(Step::Next)
            }
            Fast::Cast {
                signed,
                src,
                dst,
                from,
                to,
            } => {
                let Value::Int(x) = &regs[*src] else {
                    return None;
                };
                let wide = if *signed {
                    sext(*x, *from) as u64
                } else {
                    *x as u64 & mask(*from)
                };
                put_int(&mut regs[*dst], (wide & mask(*to)) as i64);
                Some(Step::Next)
            }
            Fast::Select { cond, a, b, dst } => {
                let Value::Int(c) = &regs[*cond] else {
                    return None;
                };
                regs[*dst] = if *c & 1 != 0 {
                    regs[*a].clone()
                } else {
                    regs[*b].clone()
                };
                Some(Step::Next)
            }
            Fast::Shift {
                op,
                a,
                b,
                dst,
                bits,
            } => {
                let (Value::Int(x), Value::Int(y)) = (&regs[*a], &regs[*b]) else {
                    return None;
                };
                let by = *y as u64 & mask(*bits);
                // (a shift by the width or more is the dialect's to report)
                if by >= u64::from(*bits) {
                    return None;
                }
                let ux = *x as u64 & mask(*bits);
                let r = match op {
                    Sh::Left => ux << by,
                    Sh::RightLogical => ux >> by,
                    Sh::RightArith => (sext(*x, *bits) >> by) as u64,
                } & mask(*bits);
                put_int(&mut regs[*dst], r as i64);
                Some(Step::Next)
            }
            Fast::Div {
                op,
                a,
                b,
                dst,
                bits,
            } => {
                let (Value::Int(x), Value::Int(y)) = (&regs[*a], &regs[*b]) else {
                    return None;
                };
                let (ux, uy) = (*x as u64 & mask(*bits), *y as u64 & mask(*bits));
                // (a division by zero, and the one signed division that does not fit, are the dialect's to report)
                if uy == 0 {
                    return None;
                }
                let (sx, sy) = (sext(*x, *bits), sext(*y, *bits));
                let r = match op {
                    Dv::UDiv => ux / uy,
                    Dv::URem => ux % uy,
                    Dv::SDiv | Dv::SRem => {
                        if sy == -1 && sx == sext(1i64 << (*bits - 1), *bits) {
                            return None;
                        }
                        (if matches!(op, Dv::SDiv) {
                            sx / sy
                        } else {
                            sx % sy
                        }) as u64
                    }
                } & mask(*bits);
                put_int(&mut regs[*dst], r as i64);
                Some(Step::Next)
            }
            Fast::FCmp { pred, a, b, dst } => {
                let (Value::Float(x), Value::Float(y)) = (&regs[*a], &regs[*b]) else {
                    return None;
                };
                let r = pred.test(*x, *y);
                put_int(&mut regs[*dst], r as i64);
                Some(Step::Next)
            }
            Fast::Extract { src, at, dst } => {
                let Value::Struct(fields) = &regs[*src] else {
                    return None;
                };
                let field = fields.get(*at)?.clone();
                match field {
                    Value::Int(x) => put_int(&mut regs[*dst], x),
                    other => regs[*dst] = other,
                }
                Some(Step::Next)
            }
            Fast::LoadStruct { addr, dst, fields } => {
                if super::heap::active() {
                    return None;
                }
                let Value::Int(at) = &regs[*addr] else {
                    return None;
                };
                let at = *at as u64 as usize;
                // SAFETY: the program's pointer, as in the dialect's `llvm.load`
                let values: Vec<Value> =
                    fields.iter().map(|&(offset, mem)| unsafe { read_mem(at + offset, mem) }).collect();
                regs[*dst] = Value::Struct(std::sync::Arc::new(values));
                Some(Step::Next)
            }
            Fast::StoreStruct { value, addr, fields } => {
                if super::heap::active() {
                    return None;
                }
                let Value::Int(at) = &regs[*addr] else {
                    return None;
                };
                let at = *at as u64 as usize;
                let Value::Struct(items) = &regs[*value] else {
                    return None;
                };
                if items.len() != fields.len() {
                    return None;
                }
                // SAFETY: as for the load
                for (&(offset, mem), item) in fields.iter().zip(items.iter()) {
                    if !unsafe { write_mem(at + offset, mem, item) } {
                        return None;
                    }
                }
                Some(Step::Next)
            }
            Fast::Make { fields, dst } => {
                let values: Vec<Value> = fields.iter().map(|&f| regs[f].clone()).collect();
                regs[*dst] = Value::Struct(std::sync::Arc::new(values));
                Some(Step::Next)
            }
            Fast::Float {
                op,
                a,
                b,
                dst,
                single,
            } => {
                let (Value::Float(x), Value::Float(y)) = (&regs[*a], &regs[*b]) else {
                    return None;
                };
                let r = match op {
                    FBin::Add => x + y,
                    FBin::Sub => x - y,
                    FBin::Mul => x * y,
                    FBin::Div => x / y,
                };
                put_float(&mut regs[*dst], if *single { r as f32 as f64 } else { r });
                Some(Step::Next)
            }
        }
    }
}

/// The value of type `mem` at `at`.
///
/// # Safety
/// `at` must be an address the program may read `mem` bytes from.
#[inline(always)]
unsafe fn read_mem(at: usize, mem: Mem) -> Value {
    unsafe {
        match mem {
            Mem::Int(1) => Value::Int((at as *const u8).read_unaligned() as i64),
            Mem::Int(2) => Value::Int((at as *const u16).read_unaligned() as i64),
            Mem::Int(4) => Value::Int((at as *const u32).read_unaligned() as i64),
            Mem::Int(_) => Value::Int((at as *const u64).read_unaligned() as i64),
            Mem::F32 => Value::Float((at as *const f32).read_unaligned() as f64),
            Mem::F64 => Value::Float((at as *const f64).read_unaligned()),
        }
    }
}

/// Writes `value` as `mem` at `at`; `false` when the value is not the kind `mem` is.
///
/// # Safety
/// `at` must be an address the program may write `mem` bytes to.
#[inline(always)]
unsafe fn write_mem(at: usize, mem: Mem, value: &Value) -> bool {
    unsafe {
        match (mem, value) {
            (Mem::Int(1), Value::Int(n)) => (at as *mut u8).write_unaligned(*n as u8),
            (Mem::Int(2), Value::Int(n)) => (at as *mut u16).write_unaligned(*n as u16),
            (Mem::Int(4), Value::Int(n)) => (at as *mut u32).write_unaligned(*n as u32),
            (Mem::Int(_), Value::Int(n)) => (at as *mut u64).write_unaligned(*n as u64),
            (Mem::F32, Value::Float(f)) => (at as *mut f32).write_unaligned(*f as f32),
            (Mem::F64, Value::Float(f)) => (at as *mut f64).write_unaligned(*f),
            _ => return false,
        }
    }
    true
}

/// Writes an integer to a register: when it holds one already (a loop's registers do), only the number changes and nothing is dropped.
#[inline(always)]
fn put_int(slot: &mut Value, x: i64) {
    if let Value::Int(old) = slot {
        *old = x;
    } else {
        *slot = Value::Int(x);
    }
}

#[inline(always)]
fn put_float(slot: &mut Value, x: f64) {
    if let Value::Float(old) = slot {
        *old = x;
    } else {
        *slot = Value::Float(x);
    }
}

/// `regs[to] = regs[from]`, the number copied when it is one.
#[inline(always)]
fn copy_reg(regs: &mut [Value], from: usize, to: usize) {
    match regs[from] {
        Value::Int(x) => put_int(&mut regs[to], x),
        Value::Float(x) => put_float(&mut regs[to], x),
        _ => regs[to] = regs[from].clone(),
    }
}

/// All reads happen before any write (a block can pass its own arguments to itself in another order).
#[inline]
fn shuffle(regs: &mut [Value], moves: &Moves) {
    if let [(from, to)] = moves.as_slice() {
        copy_reg(regs, *from, *to);
        return;
    }
    // in order, when no write is read by a move after it (the usual loop: `%i+1` and an accumulator): no copies are held
    let moves_slice = moves.as_slice();
    if (0..moves_slice.len())
        .all(|i| (i + 1..moves_slice.len()).all(|j| moves_slice[j].0 != moves_slice[i].1))
    {
        for (from, to) in moves_slice {
            if from != to {
                copy_reg(regs, *from, *to);
            }
        }
        return;
    }
    let held: SmallVec<[Value; 4]> = moves.iter().map(|(from, _)| regs[*from].clone()).collect();
    for ((_, to), value) in moves.iter().zip(held) {
        regs[*to] = value;
    }
}

/// One block: the slots its arguments go to, and its ops in order.
pub struct BlockCode {
    pub id: BlockId,
    pub args: Vec<usize>,
    pub instrs: Vec<Instr>,
}

/// A function: its blocks (the first is the entry) and the size of its register file.
/// Maps the ids of a function's values, or of its blocks, to dense places `0..n`.
///
/// Ids are numbered over the whole module, so a function's own can lie anywhere in it (inlined code gets the last ones). A table
/// from its lowest to its highest would then be as long as the module, once for every function: ids far apart are looked up.
#[derive(Clone)]
pub(crate) enum SlotMap {
    /// Ids close together, each at its distance from the lowest: a subtraction, no table.
    Dense { base: u32, len: usize },
    /// Ids close together but placed by their order: a table from the lowest to the highest (`u32::MAX`: not one of them).
    Table { base: u32, places: Vec<u32> },
    /// Ids far apart.
    Sparse(dark_lang_adt::map::FastMap<u32, u32>),
}

impl SlotMap {
    /// The lowest of `ids` and how many numbers there are from it to the highest, if that is not many more than the ids.
    fn close(ids: &[u32]) -> Option<(u32, usize)> {
        let (low, high) = (*ids.iter().min()?, *ids.iter().max()?);
        let span = (high - low) as usize + 1;
        (span <= ids.len().saturating_mul(2).saturating_add(16)).then_some((low, span))
    }

    /// For values, whose places need not be in any order: the map and how many places it has.
    fn of_values(ids: &[u32]) -> (SlotMap, usize) {
        match Self::close(ids) {
            Some((base, len)) => (SlotMap::Dense { base, len }, len),
            None => (Self::sparse(ids), ids.len()),
        }
    }

    /// Each of `ids`, all different, to where it is among them.
    fn in_order(ids: &[u32]) -> SlotMap {
        let Some((base, len)) = Self::close(ids) else { return Self::sparse(ids) };
        let mut places = vec![u32::MAX; len];
        for (place, &id) in ids.iter().enumerate() {
            places[(id - base) as usize] = place as u32;
        }
        SlotMap::Table { base, places }
    }

    fn sparse(ids: &[u32]) -> SlotMap {
        SlotMap::Sparse(ids.iter().enumerate().map(|(place, &id)| (id, place as u32)).collect())
    }

    #[inline(always)]
    pub(crate) fn get(&self, id: u32) -> Option<usize> {
        match self {
            SlotMap::Dense { base, len } => {
                let at = id.checked_sub(*base)? as usize;
                (at < *len).then_some(at)
            }
            SlotMap::Table { base, places } => match *places.get(id.checked_sub(*base)? as usize)? {
                u32::MAX => None,
                place => Some(place as usize),
            },
            SlotMap::Sparse(map) => map.get(&id).map(|&place| place as usize),
        }
    }
}

pub struct FuncCode {
    pub blocks: Vec<BlockCode>,
    /// Slots of the register file (one per value the function defines).
    pub slots: usize,
    /// The values the function defines, with their slots (what a debugger shows).
    pub defined: Vec<(ValueId, usize)>,
    slot_map: SlotMap,
    /// Where each block is in `blocks`.
    block_map: SlotMap,
    /// How many times each block was entered by a branch, and how many times the function was called, in the interpreter (what a JIT reads to find the
    /// blocks that never run, see [`super::osr`]'s sibling, `deopt`).
    pub entries: Vec<std::sync::atomic::AtomicU32>,
    pub calls: std::sync::atomic::AtomicU32,
    /// Whether the function takes from the stack of allocas (so its activation must give it back).
    pub uses_stack: bool,
    /// Every value of the function is a number (an integer of up to 64 bits, a float of up to 64, an address): its registers hold nothing that is freed, so
    /// the frame is dropped by moving the end of the register file back.
    pub scalar_only: bool,
    /// The other interpreter's code for the function, when it qualifies for it (see [`super::bc`]). The VM owns it: the code holds this function, so a
    /// strong handle here would keep both, and the IR context they were made in, for ever.
    pub(super) bc: std::sync::OnceLock<Option<std::sync::Weak<super::bc::Bc>>>,
    /// The plans for continuing the function in native code from a loop header (`osr`), made when a loop gets hot.
    osr: std::sync::Mutex<
        std::collections::HashMap<(usize, bool), Option<std::sync::Arc<super::osr::Plan>>>,
    >,
}

impl FuncCode {
    pub fn build(ctx: &Context, module: &Module, func: OpId) -> Result<FuncCode, String> {
        let region = *module
            .op(func)
            .regions
            .first()
            .ok_or("a function with no body")?;
        Self::build_in(ctx, module, region, None)
    }

    /// The code of a region nested in a function (the body of a parallel loop), run on a copy of the register file of the function that holds it: its
    /// values have the slots they have there.
    pub fn build_nested(
        ctx: &Context,
        module: &Module,
        region: crate::parser::ir::ids::RegionId,
        outer: &FuncCode,
    ) -> Result<FuncCode, String> {
        Self::build_in(ctx, module, region, Some(outer))
    }

    fn build_in(
        ctx: &Context,
        module: &Module,
        region: crate::parser::ir::ids::RegionId,
        outer: Option<&FuncCode>,
    ) -> Result<FuncCode, String> {
        let blocks = module.region(region).blocks.clone();
        if blocks.is_empty() {
            return Err("a function with no body".into());
        }
        // the values the function defines (nested regions too)
        let mut ids: Vec<ValueId> = Vec::new();
        let mut note = |v: ValueId| ids.push(v);
        fn walk(
            module: &Module,
            region: crate::parser::ir::ids::RegionId,
            note: &mut impl FnMut(ValueId),
        ) {
            for &block in &module.region(region).blocks {
                module.block(block).args.iter().for_each(|&a| note(a));
                for op in module.block_ops(block) {
                    module.op(op).results.iter().for_each(|&(r, _)| note(r));
                    for &inner in module.op(op).regions.iter() {
                        walk(module, inner, note);
                    }
                }
            }
        }
        walk(module, region, &mut note);
        let (slot_map, slots) = match outer {
            Some(outer) => (outer.slot_map.clone(), outer.slots),
            None => SlotMap::of_values(&ids.iter().map(|v| v.index()).collect::<Vec<_>>()),
        };
        let block_map = SlotMap::in_order(&blocks.iter().map(|b| b.index()).collect::<Vec<_>>());
        let mut out = Vec::with_capacity(blocks.len());
        for &block in &blocks {
            let args = module
                .block(block)
                .args
                .iter()
                .map(|&a| slot_map.get(a.index()).expect("block arg in slot_map"))
                .collect();
            let instrs = module
                .block_ops(block)
                .map(|op| {
                    let data = module.op(op);
                    Instr {
                        op,
                        op_id: data.op_id,
                        dialect: module.resolve_dialect(ctx, data.dialect),
                        name: module.op_name(op),
                        fast: None,
                    }
                })
                .collect();
            out.push(BlockCode {
                id: block,
                args,
                instrs,
            });
        }
        let defined = match outer {
            Some(outer) => outer.defined.clone(),
            None => ids
                .iter()
                .map(|&v| (v, slot_map.get(v.index()).expect("defined value in slot_map")))
                .collect(),
        };
        let n_blocks = out.len();
        let mut code = FuncCode {
            blocks: out,
            slots,
            defined,
            slot_map,
            block_map,
            entries: (0..n_blocks).map(|_| Default::default()).collect(),
            calls: Default::default(),
            uses_stack: true,
            scalar_only: false,
            bc: Default::default(),
            osr: Default::default(),
        };
        code.scalar_only = ids.iter().all(|&v| {
            let ty = module.value(v).ty;
            matches!(
                ctx.get_type(ty.base()),
                Some(Type::Integer(1..=64) | Type::Index | Type::Ptr | Type::Float(FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64))
            )
        });
        code.uses_stack = code.blocks.iter().any(|b| b.instrs.iter().any(|i| i.name.contains("alloca")));
        for b in 0..code.blocks.len() {
            for i in 0..code.blocks[b].instrs.len() {
                let fast = code.fast_of(
                    ctx,
                    module,
                    code.blocks[b].instrs[i].op,
                    code.blocks[b].instrs[i].op_id,
                );
                code.blocks[b].instrs[i].fast = fast;
            }
        }
        Ok(code)
    }

    fn fast_of(&self, ctx: &Context, module: &Module, op: OpId, op_id: DialectOpId) -> Option<Fast> {
        use crate::parser::ir::dialect::op_id::{AggregateOp, ArithOp, CfOp, FuncOp, LlvmOp};
        let data = module.op(op);
        let slot = |v: ValueId| self.slot(v);
        let bits_of = |v: ValueId| {
            num::int_bits(ctx, module.value(v).ty, module.target.pointer_width())
                .filter(|b| (1..=64).contains(b))
        };
        let moves = |succ: usize| -> Option<(usize, Moves)> {
            let s = data.successors.get(succ)?;
            let to = self.block(s.block)?;
            let params = &self.blocks[to].args;
            if params.len() != s.args.len() {
                return None;
            }
            let moves = s
                .args
                .iter()
                .zip(params)
                .map(|(u, &dst)| Some((slot(u.value)?, dst)))
                .collect::<Option<Moves>>()?;
            Some((to, moves))
        };
        match op_id {
            ArithOp::CONSTANT if num::float_kind(ctx, module.value(data.results.first()?.0).ty).is_some() => {
                let &(result, _) = data.results.first()?;
                let kind = num::float_kind(ctx, module.value(result).ty)?;
                let value = match attr_of(ctx, module, op, "value")? {
                    AttrValue::Real(id, _) => {
                        let r = module.real(*id)?;
                        num::literal(kind, &r.mantissa, &r.exponent, r.is_decimal).ok()?
                    }
                    AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
                        AttrValue::Real(id, _) => {
                            let r = module.real(*id)?;
                            num::literal(kind, &r.mantissa, &r.exponent, r.is_decimal).ok()?
                        }
                        AttrValue::Int(id, _) => {
                            num::literal(kind, module.integer(*id)?, &rug::Integer::from(0), true).ok()?
                        }
                        _ => return None,
                    },
                    AttrValue::Int(id, _) => num::literal(kind, module.integer(*id)?, &rug::Integer::from(0), true).ok()?,
                    _ => return None,
                };
                matches!(value, Value::Float(_)).then_some(())?;
                Some(Fast::Const {
                    dst: slot(result)?,
                    value,
                })
            }
            ArithOp::CONSTANT => {
                let &(result, _) = data.results.first()?;
                let bits = bits_of(result)?;
                let n = attr_integer(ctx, module, op, "value")?;
                num::fits(&n, bits).then_some(())?;
                Some(Fast::Const {
                    dst: slot(result)?,
                    value: num::from_integer(n, bits),
                })
            }
            ArithOp::ADDI | ArithOp::SUBI | ArithOp::MULI | ArithOp::ANDI | ArithOp::ORI
            | ArithOp::XORI => {
                let (&(result, _), [a, b]) = (data.results.first()?, &data.operands[..]) else {
                    return None;
                };
                let op = match op_id {
                    ArithOp::ADDI => Bin::Add,
                    ArithOp::SUBI => Bin::Sub,
                    ArithOp::MULI => Bin::Mul,
                    ArithOp::ANDI => Bin::And,
                    ArithOp::ORI => Bin::Or,
                    _ => Bin::Xor,
                };
                Some(Fast::Bin {
                    op,
                    a: slot(a.value)?,
                    b: slot(b.value)?,
                    dst: slot(result)?,
                    bits: bits_of(result)?,
                })
            }
            ArithOp::INDEX_CAST
            | ArithOp::INDEX_CASTUI
            | ArithOp::EXTSI
            | ArithOp::EXTUI
            | ArithOp::TRUNCI => {
                let (&(result, _), [a]) = (data.results.first()?, &data.operands[..]) else {
                    return None;
                };
                Some(Fast::Cast {
                    signed: matches!(op_id, ArithOp::INDEX_CAST | ArithOp::EXTSI),
                    src: slot(a.value)?,
                    dst: slot(result)?,
                    from: bits_of(a.value)?,
                    to: bits_of(result)?,
                })
            }
            ArithOp::SELECT => {
                let (&(result, _), [c, a, b]) = (data.results.first()?, &data.operands[..]) else {
                    return None;
                };
                bits_of(c.value).filter(|&b| b == 1)?;
                Some(Fast::Select {
                    cond: slot(c.value)?,
                    a: slot(a.value)?,
                    b: slot(b.value)?,
                    dst: slot(result)?,
                })
            }
            ArithOp::SHLI | ArithOp::SHRUI | ArithOp::SHRSI => {
                let (&(result, _), [a, b]) = (data.results.first()?, &data.operands[..]) else {
                    return None;
                };
                let op = match op_id {
                    ArithOp::SHLI => Sh::Left,
                    ArithOp::SHRUI => Sh::RightLogical,
                    _ => Sh::RightArith,
                };
                Some(Fast::Shift {
                    op,
                    a: slot(a.value)?,
                    b: slot(b.value)?,
                    dst: slot(result)?,
                    bits: bits_of(result)?,
                })
            }
            ArithOp::DIVSI | ArithOp::DIVUI | ArithOp::REMSI | ArithOp::REMUI => {
                let (&(result, _), [a, b]) = (data.results.first()?, &data.operands[..]) else {
                    return None;
                };
                let op = match op_id {
                    ArithOp::DIVSI => Dv::SDiv,
                    ArithOp::DIVUI => Dv::UDiv,
                    ArithOp::REMSI => Dv::SRem,
                    _ => Dv::URem,
                };
                Some(Fast::Div {
                    op,
                    a: slot(a.value)?,
                    b: slot(b.value)?,
                    dst: slot(result)?,
                    bits: bits_of(result)?,
                })
            }
            ArithOp::CMPI => {
                let (&(result, _), [a, b]) = (data.results.first()?, &data.operands[..]) else {
                    return None;
                };
                let pred = cmpi_predicate(ctx, module, op)?;
                Some(Fast::Cmp {
                    pred,
                    a: slot(a.value)?,
                    b: slot(b.value)?,
                    dst: slot(result)?,
                    bits: bits_of(a.value)?,
                })
            }
            ArithOp::CMPF => {
                let (&(result, _), [a, b]) = (data.results.first()?, &data.operands[..]) else {
                    return None;
                };
                // (a float of up to 64 bits is an `f64` rounded to its type: it compares as one)
                matches!(num::float_kind(ctx, module.value(a.value).ty)?, FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64).then_some(())?;
                let name = match attr_of(ctx, module, op, "predicate")? {
                    AttrValue::Id(id, _) => module.get_ident(*id).to_owned(),
                    AttrValue::Str(id, _) => module.get_string(*id).to_owned(),
                    _ => return None,
                };
                Some(Fast::FCmp {
                    pred: FPred::parse(&name)?,
                    a: slot(a.value)?,
                    b: slot(b.value)?,
                    dst: slot(result)?,
                })
            }
            LlvmOp::LOAD | LlvmOp::STORE => {
                let (ty, addr, value) = if op_id == LlvmOp::LOAD {
                    (
                        module.value(data.results.first()?.0).ty,
                        slot(data.operands.first()?.value)?,
                        slot(data.results.first()?.0)?,
                    )
                } else {
                    (
                        module.value(data.operands.first()?.value).ty,
                        slot(data.operands.get(1)?.value)?,
                        slot(data.operands.first()?.value)?,
                    )
                };
                let mem_of = |ty| -> Option<Mem> {
                    if let Some(bits) = num::int_bits(ctx, ty, module.target.pointer_width())
                        .filter(|b| matches!(b, 8 | 16 | 32 | 64))
                    {
                        Some(Mem::Int((bits / 8) as u8))
                    } else {
                        match num::float_kind(ctx, ty)? {
                            FloatKind::F32 => Some(Mem::F32),
                            FloatKind::F64 => Some(Mem::F64),
                            _ => None,
                        }
                    }
                };
                // a struct of scalars: each field at its offset
                if let Some(Type::Struct { fields, .. }) = ctx.get_type(ty.base()) {
                    let offsets = crate::parser::ir::layout::field_offsets(module, ctx, ty)?;
                    let fields: Vec<(usize, Mem)> = fields
                        .iter()
                        .zip(offsets)
                        .map(|(f, at)| Some((at as usize, mem_of(f.ty)?)))
                        .collect::<Option<_>>()?;
                    return Some(if op_id == LlvmOp::LOAD {
                        Fast::LoadStruct { addr, dst: value, fields }
                    } else {
                        Fast::StoreStruct { value, addr, fields }
                    });
                }
                // an array of scalars: each element at `i * stride`
                if let Some(Type::Array { elem, len }) = ctx.get_type(ty.base()) {
                    if let (Some(n), Some(mem)) = (len.value(), mem_of(*elem)) {
                        if n <= 4096 {
                            let stride = super::memory::size_of(module, ctx, *elem).ok()?;
                            let fields: Vec<(usize, Mem)> =
                                (0..n as usize).map(|i| (i * stride as usize, mem)).collect();
                            return Some(if op_id == LlvmOp::LOAD {
                                Fast::LoadStruct { addr, dst: value, fields }
                            } else {
                                Fast::StoreStruct { value, addr, fields }
                            });
                        }
                    }
                }
                let mem = mem_of(ty)?;
                Some(if op_id == LlvmOp::LOAD {
                    Fast::Load {
                        addr,
                        dst: value,
                        mem,
                    }
                } else {
                    Fast::Store { value, addr, mem }
                })
            }
            LlvmOp::GEP => {
                let AttrValue::Type(elem, _) = attr_of(ctx, module, op, "elem_type")? else {
                    return None;
                };
                let step = super::memory::size_of(module, ctx, *elem).ok()? as i64;
                let [base, count] = &data.operands[..] else {
                    return None;
                };
                // one index, which is the operand
                let Some(AttrValue::DenseArray { values, .. } | AttrValue::List(values, _)) = attr_of(ctx, module, op, "rawConstantIndices") else {
                    return None;
                };
                if values.len() != 1 {
                    return None;
                }
                Some(Fast::Offset {
                    base: slot(base.value)?,
                    count: slot(count.value)?,
                    step,
                    dst: slot(data.results.first()?.0)?,
                })
            }
            ArithOp::ADDF | ArithOp::SUBF | ArithOp::MULF | ArithOp::DIVF => {
                let (&(result, _), [a, b]) = (data.results.first()?, &data.operands[..]) else {
                    return None;
                };
                let single = match num::float_kind(ctx, module.value(result).ty)? {
                    FloatKind::F32 => true,
                    FloatKind::F64 => false,
                    _ => return None,
                };
                let op = match op_id {
                    ArithOp::ADDF => FBin::Add,
                    ArithOp::SUBF => FBin::Sub,
                    ArithOp::MULF => FBin::Mul,
                    _ => FBin::Div,
                };
                Some(Fast::Float {
                    op,
                    a: slot(a.value)?,
                    b: slot(b.value)?,
                    dst: slot(result)?,
                    single,
                })
            }
            // (a call with several results is taken apart by the interpreter's own `finish_call`)
            FuncOp::CALL if data.results.len() <= 1 => {
                let callee = match attr_of(ctx, module, op, "callee")? {
                    AttrValue::Id(id, _) => module.get_ident(*id).to_owned(),
                    AttrValue::Str(id, _) => module.get_string(*id).to_owned(),
                    AttrValue::SymbolRef(path, _) => module.get_ident(*path.last()?).to_owned(),
                    _ => return None,
                };
                let args = data
                    .operands
                    .iter()
                    .map(|u| slot(u.value))
                    .collect::<Option<Vec<_>>>()?;
                Some(Fast::Call {
                    callee: callee.into(),
                    args,
                    result: match data.results.first() {
                        Some(&(r, _)) => Some(slot(r)?),
                        None => None,
                    },
                    cache: Default::default(),
                })
            }
            AggregateOp::STRUCT_EXTRACT | AggregateOp::ARRAY_EXTRACT => {
                let (&(result, _), [a]) = (data.results.first()?, &data.operands[..]) else {
                    return None;
                };
                let ty = ctx.get_type(module.value(a.value).ty.base())?;
                let wanted = match attr_of(ctx, module, op, "field")? {
                    AttrValue::Str(s, _) => *s,
                    _ => return None,
                };
                let at = match ty {
                    Type::Array { .. } => module.get_string(wanted).parse().ok()?,
                    Type::Struct { fields, .. } => {
                        fields.iter().position(|f| f.name == wanted)?
                    }
                    _ => return None,
                };
                Some(Fast::Extract {
                    src: slot(a.value)?,
                    at,
                    dst: slot(result)?,
                })
            }
            AggregateOp::STRUCT_MAKE | AggregateOp::ARRAY_MAKE => {
                let &(result, _) = data.results.first()?;
                let fields = data
                    .operands
                    .iter()
                    .map(|u| slot(u.value))
                    .collect::<Option<Vec<_>>>()?;
                Some(Fast::Make {
                    fields,
                    dst: slot(result)?,
                })
            }
            CfOp::BR => {
                let (to, moves) = moves(0)?;
                Some(Fast::Br { to, moves })
            }
            CfOp::COND_BR => Some(Fast::CondBr {
                cond: slot(data.operands.first()?.value)?,
                then: moves(0)?,
                otherwise: moves(1)?,
            }),
            FuncOp::RETURN => match &data.operands[..] {
                [] => Some(Fast::Ret { src: None }),
                [v] => Some(Fast::Ret {
                    src: Some(slot(v.value)?),
                }),
                _ => None,
            },
            _ => None,
        }
    }

    /// The position of `block` in [`FuncCode::blocks`].
    pub fn block(&self, block: BlockId) -> Option<usize> {
        self.block_map.get(block.index())
    }

    /// The slot of a value of this function.
    #[inline(always)]
    pub fn slot(&self, value: ValueId) -> Option<usize> {
        self.slot_map.get(value.index())
    }

    /// The plan for native code that continues the function from block number `header`, made once.
    ///
    /// With `native`, the plan of code that is built (see [`super::osr::native_plan`]); without, the one the interpreter needs.
    pub fn osr_plan(
        &self,
        module: &Module,
        func: OpId,
        header: usize,
        native: bool,
    ) -> Option<std::sync::Arc<super::osr::Plan>> {
        let mut plans = self.osr.lock().expect("not poisoned");
        plans
            .entry((header, native))
            .or_insert_with(|| {
                if native {
                    super::osr::native_plan(module, func, header)
                } else {
                    super::osr::plan(module, func, header)
                }
                .map(std::sync::Arc::new)
            })
            .clone()
    }

    /// Counts one entry of block `to` by a branch. A count read by another thread (the JIT looking for blocks that never ran) need not be exact: a plain load
    /// and store, not the locked add of an atomic increment, which a loop pays at every trip.
    #[inline(always)]
    pub fn note_entry(&self, to: usize) {
        let count = &self.entries[to];
        count.store(
            count.load(std::sync::atomic::Ordering::Relaxed).wrapping_add(1),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// The predicate of an `arith.cmpi` (named, or the number of its place in the list).
pub(super) fn cmpi_predicate(ctx: &Context, module: &Module, op: OpId) -> Option<Pred> {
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
    Some(match attr_of(ctx, module, op, "predicate")? {
        AttrValue::Id(id, _) => NAMES.iter().find(|(n, _)| *n == module.get_ident(*id))?.1,
        AttrValue::Str(id, _) => NAMES.iter().find(|(n, _)| *n == module.get_string(*id))?.1,
        other => NAMES.get(int_of(module, ctx, other)? as usize)?.1,
    })
}

pub(super) fn attr_of<'a>(ctx: &'a Context, module: &Module, op: OpId, key: &str) -> Option<&'a AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v)),
        _ => None,
    }
}

pub(super) fn int_of(module: &Module, ctx: &Context, attr: &AttrValue) -> Option<i64> {
    match attr {
        AttrValue::Int(id, _) => module.get_int(*id).map(|n| n as i64),
        AttrValue::Bool(b, _) => Some(*b as i64),
        AttrValue::Typed { value, .. } => ctx.get_attr(*value).and_then(|v| int_of(module, ctx, v)),
        _ => None,
    }
}

pub(super) fn attr_integer(ctx: &Context, module: &Module, op: OpId, key: &str) -> Option<rug::Integer> {
    fn of(ctx: &Context, module: &Module, attr: &AttrValue) -> Option<rug::Integer> {
        match attr {
            AttrValue::Int(id, _) => module.integer(*id).cloned(),
            AttrValue::Bool(b, _) => Some(rug::Integer::from(*b as i32)),
            AttrValue::Typed { value, .. } => ctx.get_attr(*value).and_then(|v| of(ctx, module, v)),
            _ => None,
        }
    }
    of(ctx, module, attr_of(ctx, module, op, key)?)
}

#[cfg(test)]
mod tests {
    use super::SlotMap;

    /// Ids at both ends of a module take what there are of them, not what lies between.
    #[test]
    fn ids_far_apart_are_looked_up_not_tabled() {
        let ids = [3, 4, 4_000_000, 4_000_001];
        for map in [SlotMap::in_order(&ids), SlotMap::of_values(&ids).0] {
            assert!(matches!(&map, SlotMap::Sparse(map) if map.len() == ids.len()));
            assert_eq!(ids.map(|id| map.get(id)), [0, 1, 2, 3].map(Some));
            assert_eq!(map.get(5), None);
        }
        let close = SlotMap::in_order(&[9, 7, 8]);
        assert!(matches!(&close, SlotMap::Table { places, .. } if places.len() == 3));
        assert_eq!([7, 8, 9, 6, 10].map(|id| close.get(id)), [Some(1), Some(2), Some(0), None, None]);
    }
}
