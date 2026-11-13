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
    /// A struct or array of numbers, as its numbers one after the other: `hi` is the first of its slots, and `aggs[n]` says how they are grouped.
    Agg(u32),
}

/// How the words of an aggregate group into the values the first interpreter holds (a struct and an array are both a list of values).
enum Shape {
    Leaf(Ty),
    Group(Vec<Shape>),
}

impl Shape {
    fn leaves(&self) -> usize {
        match self {
            Shape::Leaf(_) => 1,
            Shape::Group(items) => items.iter().map(Shape::leaves).sum(),
        }
    }

    fn unflatten(&self, words: &mut impl Iterator<Item = i64>) -> Value {
        match self {
            Shape::Leaf(t) => {
                let w = words.next().unwrap_or(0);
                if *t == Ty::Float { Value::Float(f64::from_bits(w as u64)) } else { Value::Int(w) }
            }
            Shape::Group(items) => Value::Struct(Arc::new(items.iter().map(|s| s.unflatten(words)).collect())),
        }
    }

    fn flatten(&self, v: &Value, out: &mut Vec<i64>) -> Option<()> {
        match (self, v) {
            (Shape::Leaf(Ty::Float), Value::Float(f)) => out.push(f.to_bits() as i64),
            (Shape::Leaf(_), Value::Int(n)) => out.push(*n),
            (Shape::Group(items), Value::Struct(values)) if items.len() == values.len() => {
                for (s, v) in items.iter().zip(values.iter()) {
                    s.flatten(v, out)?;
                }
            }
            _ => return None,
        }
        Some(())
    }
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
        (Value::Struct(_), Ty::Agg(_)) => Some((0, 0)),
        _ => None,
    }
}

fn value_from(lo: i64, hi: i64, ty: Ty) -> Value {
    match ty {
        Ty::Int => Value::Int(lo),
        Ty::Float => Value::Float(f64::from_bits(lo as u64)),
        Ty::Wide(_) => Value::Wide(Arc::new(rug::Integer::from(((hi as u64 as u128) << 64) | (lo as u64 as u128)))),
        // (a boxed value, an aggregate, is not made from a pair of words)
        Ty::Boxed | Ty::Agg(_) => Value::Int(0),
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
    /// `n` words from `s` to `d`.
    Copy { d: u32, s: u32, n: u32 },
    /// A struct of numbers read from or written to memory: each word's offset and how it sits.
    LoadAgg { addr: u32, d: u32, items: Box<[(u32, Mem)]> },
    StoreAgg { v: u32, addr: u32, items: Box<[(u32, Mem)]> },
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
    /// The shapes of the aggregates the function holds.
    aggs: Vec<Shape>,
    /// Where each op is in the function: its block and its place in it (what a report of where memory was made names).
    origin: Vec<(u32, u32)>,
    sites: Vec<Site>,
    name: Arc<str>,
    unit: Arc<Unit>,
    func: OpId,
    code: Arc<code::FuncCode>,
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

/// A function built while another is being built: its result waits for the outermost one, as it may rest on the assumption that a function on the way to it
/// (one it calls, that calls it back) can be run here.
struct Tentative {
    code: Arc<code::FuncCode>,
    built: Option<Arc<Bc>>,
    /// It was built on that assumption.
    assumed: bool,
}

thread_local! {
    /// The functions being built, innermost last.
    static BUILDING: std::cell::RefCell<Vec<FuncId>> = const { std::cell::RefCell::new(Vec::new()) };
    static TENTATIVE: std::cell::RefCell<Vec<Tentative>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Whether what is being built called a function that is being built (and took it to be fine).
    static ASSUMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

mod build;
mod exec;

impl Bc {
    /// The value in `slot` of the frame whose words start at `r` (`boxed` are the frame's boxed registers).
    fn read(&self, slot: usize, r: *const i64, boxed: &[Value]) -> Value {
        // SAFETY: every slot a function names is inside its frame, which was sized when it was pushed
        let word = |i: usize| unsafe { *r.add(i) };
        let hi = self.hi[slot] as usize;
        match self.ty[slot] {
            Ty::Boxed => boxed[hi].clone(),
            Ty::Agg(n) => self.aggs[n as usize].unflatten(&mut (hi..).map(word)),
            t => value_from(word(slot), if self.hi[slot] != NONE { word(hi) } else { 0 }, t),
        }
    }

    /// Puts `v` in `slot`; `false` when it is not what the slot's type says.
    fn write(&self, slot: usize, v: Value, r: *mut i64, boxed: &mut [Value]) -> bool {
        let hi = self.hi[slot] as usize;
        let put = |i: usize, w: i64| {
            // SAFETY: as in `read`
            unsafe { *r.add(i) = w }
        };
        match self.ty[slot] {
            Ty::Boxed => boxed[hi] = v,
            Ty::Agg(n) => {
                let mut out = Vec::new();
                if self.aggs[n as usize].flatten(&v, &mut out).is_none() {
                    return false;
                }
                for (k, w) in out.into_iter().enumerate() {
                    put(hi + k, w);
                }
            }
            t => {
                let Some((lo, high)) = words_of(&v, t) else { return false };
                put(slot, lo);
                if self.hi[slot] != NONE {
                    put(hi, high);
                }
            }
        }
        true
    }
}

impl Vm {
    /// The engine's code for the function of `callable`, when it qualifies (built once).
    pub(super) fn bc_for(&self, callable: &Arc<Callable>) -> Option<Arc<Bc>> {
        let Callable::Ir { unit, op, id, code, .. } = &**callable else {
            return None;
        };
        let fc = self.function_code(unit, *op, code).ok()?;
        if let Some(done) = fc.bc.get() {
            return done.clone();
        }
        // built a moment ago, in the same making: the result is waiting
        if let Some(t) = TENTATIVE.with(|t| t.borrow().iter().find(|t| Arc::ptr_eq(&t.code, &fc)).map(|t| t.built.clone())) {
            return t;
        }
        // asked for while it is being built: the caller takes it to be fine (see `callee_ok`)
        if BUILDING.with(|b| b.borrow().contains(id)) {
            return None;
        }
        let outer = ASSUMED.with(|a| a.replace(false));
        let waiting = TENTATIVE.with(|t| t.borrow().len());
        BUILDING.with(|b| b.borrow_mut().push(*id));
        let built = self.build_bc(unit, *op, *id, fc.clone());
        let outermost = BUILDING.with(|b| {
            b.borrow_mut().pop();
            b.borrow().is_empty()
        });
        let assumed = ASSUMED.with(|a| a.replace(outer));
        if assumed {
            ASSUMED.with(|a| a.set(true));
        }
        TENTATIVE.with(|t| {
            let mut t = t.borrow_mut();
            // a function that cannot be run here takes with it the ones built on the assumption that it could
            if built.is_none() {
                for entry in t.iter_mut().skip(waiting).filter(|e| e.assumed) {
                    entry.built = None;
                }
            }
            if outermost {
                for entry in t.drain(..) {
                    let _ = entry.code.bc.set(entry.built);
                }
            } else {
                t.push(Tentative { code: fc.clone(), built: built.clone(), assumed });
            }
        });
        if outermost { fc.bc.get_or_init(|| built).clone() } else { built }
    }

    /// Whether the function `callable` can be run here, for a function that calls it: one that is being built is taken to be fine (a cycle of calls: the
    /// functions in it all are, or none is).
    pub(super) fn callee_ok(&self, callable: &Arc<Callable>) -> bool {
        if let Callable::Ir { id, .. } = &**callable {
            if BUILDING.with(|b| b.borrow().contains(id)) {
                ASSUMED.with(|a| a.set(true));
                return true;
            }
        }
        self.bc_for(callable).is_some()
    }


    pub(super) fn run_bc(&self, bc: &Arc<Bc>, args: &[Value]) -> Option<Result<Value, String>> {
        // (a debugger steps each op of the first interpreter)
        if self.inner.debugging.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        if args.len() != bc.params.len() {
            return None;
        }
        // (an argument that is not the number its parameter is: the first interpreter reports that)
        for (v, p) in args.iter().zip(&bc.params) {
            match p.ty {
                Ty::Agg(n) => bc.aggs[n as usize].flatten(v, &mut Vec::new())?,
                t => {
                    words_of(v, t)?;
                }
            }
        }
        Some(self.exec_bc(bc, args))
    }

    /// Whether the function `name` runs on the other interpreter (see the module's rules): for tests and for tools that show what runs where.
    pub fn runs_on_bytecode(&self, name: &str) -> bool {
        self.inner.functions.get(name).map(|c| c.clone()).is_some_and(|c| self.bc_for(&c).is_some())
    }
}
