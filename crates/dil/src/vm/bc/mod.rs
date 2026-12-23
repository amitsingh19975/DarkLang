//! Compact register bytecode interpreter for numeric/scalar IR functions.
//!
//! Functions whose ops are plain scalar/memory/aggregate operations (plus dialect fallbacks via
//! [`ExtraOp::Slow`]) are compiled once into a flat `Vec<Op>` where every instruction is 16 bytes
//! (4 instructions per cache line). Register slots live in a single contiguous `Vec<i64>` stack
//! across calls, with wide (`i65..=i128`) and aggregate values flattened into adjacent words and
//! rare boxed values (`>i128`, `f80`, `f128`, vectors, unions) kept in a side stack.

use std::sync::{Arc, OnceLock, Weak};

use dark_lang_adt::map::FastMap;
#[cfg(debug_assertions)]
use dark_lang_common::likely::{likely, unlikely};
use dark_lang_jit_asm::{SimdBinOp, SimdKind};
use smallvec::SmallVec;

use super::{
    Callable, FuncId, IN_VM, Unit, Value, Vm, code,
    code::{Bin, Dv, FBin, FPred, Fast, Mem, Pred, Sh},
    heap,
    num::{mask, sext},
    osr,
};
use crate::parser::ir::{
    ids::OpId,
    types::{FloatKind, Type},
};

const NONE: u32 = u32::MAX;
const NONE16: u16 = u16::MAX;

/// Storage representation of a register slot in the bytecode engine.
#[derive(Clone, Copy, PartialEq)]
enum Ty {
    Int,
    Float,
    Wide(u32),
    /// Stored in the frame's boxed register slice; `hi` is its index.
    Boxed,
    /// Flattened aggregate of numbers; `hi` is the first leaf slot and `aggs[n]` gives its shape.
    Agg(u32),
    /// Unboxed 128-bit SIMD vector (`v4i32`, `v2i64`, `v4f32`, `v2f64`); `hi` is the first of 2 adjacent words.
    Simd128(SimdKind),
}

/// Tree shape describing how flattened aggregate words map back to [`Value::Struct`].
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
                if *t == Ty::Float {
                    Value::Float(f64::from_bits(w as u64))
                } else {
                    Value::Int(w)
                }
            }
            Shape::Group(items) => {
                Value::Struct(Arc::new(items.iter().map(|s| s.unflatten(words)).collect()))
            }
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

#[derive(Clone, Copy)]
struct Param {
    lo: u16,
    hi: u16,
    ty: Ty,
}

fn mask128(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn sext128(x: u128, bits: u32) -> i128 {
    if bits == 0 || bits >= 128 {
        x as i128
    } else {
        ((x << (128 - bits)) as i128) >> (128 - bits)
    }
}

fn words_of(v: &Value, ty: Ty) -> Option<(i64, i64)> {
    match (v, ty) {
        (Value::Int(n), Ty::Int) => Some((*n, 0)),
        (Value::Float(f), Ty::Float) => Some((f.to_bits() as i64, 0)),
        (Value::Wide(n), Ty::Wide(_)) => {
            let x = n.to_u128_wrapping();
            Some((x as u64 as i64, (x >> 64) as u64 as i64))
        }
        (
            Value::Wide(_) | Value::BigFloat(_) | Value::Vector(_) | Value::Simd(_),
            Ty::Boxed,
        ) => Some((0, 0)),
        (Value::Struct(_), Ty::Agg(_)) => Some((0, 0)),
        _ => None,
    }
}

fn value_from(lo: i64, hi: i64, ty: Ty) -> Value {
    match ty {
        Ty::Int => Value::Int(lo),
        Ty::Float => Value::Float(f64::from_bits(lo as u64)),
        Ty::Wide(_) => Value::Wide(Arc::new(rug::Integer::from(
            ((hi as u64 as u128) << 64) | (lo as u64 as u128),
        ))),
        Ty::Boxed | Ty::Agg(_) | Ty::Simd128(_) => Value::Int(0),
    }
}

fn simd128_from_words(kind: SimdKind, w0: i64, w1: i64) -> Value {
    use crate::vm::simd::Simd;
    let lo = w0 as u64;
    let hi = w1 as u64;
    let simd = match kind {
        SimdKind::I32x4 => Simd::I32x4(wide::i32x4::new([
            lo as u32 as i32,
            (lo >> 32) as u32 as i32,
            hi as u32 as i32,
            (hi >> 32) as u32 as i32,
        ])),
        SimdKind::I64x2 => Simd::I64x2(wide::i64x2::new([w0, w1])),
        SimdKind::F32x4 => Simd::F32x4(wide::f32x4::new([
            f32::from_bits(lo as u32),
            f32::from_bits((lo >> 32) as u32),
            f32::from_bits(hi as u32),
            f32::from_bits((hi >> 32) as u32),
        ])),
        SimdKind::F64x2 => Simd::F64x2(wide::f64x2::new([
            f64::from_bits(lo),
            f64::from_bits(hi),
        ])),
    };
    Value::Simd(Arc::new(simd))
}

fn words_from_simd128(kind: SimdKind, v: &Value) -> Option<(i64, i64)> {
    use crate::vm::simd::Simd;
    match (kind, v) {
        (SimdKind::I32x4, Value::Simd(s)) => match **s {
            Simd::I32x4(v) => {
                let a = v.to_array();
                let lo = (a[0] as u32 as u64) | ((a[1] as u32 as u64) << 32);
                let hi = (a[2] as u32 as u64) | ((a[3] as u32 as u64) << 32);
                Some((lo as i64, hi as i64))
            }
            _ => None,
        },
        (SimdKind::I64x2, Value::Simd(s)) => match **s {
            Simd::I64x2(v) => {
                let a = v.to_array();
                Some((a[0], a[1]))
            }
            _ => None,
        },
        (SimdKind::F32x4, Value::Simd(s)) => match **s {
            Simd::F32x4(v) => {
                let a = v.to_array();
                let lo = (a[0].to_bits() as u64) | ((a[1].to_bits() as u64) << 32);
                let hi = (a[2].to_bits() as u64) | ((a[3].to_bits() as u64) << 32);
                Some((lo as i64, hi as i64))
            }
            _ => None,
        },
        (SimdKind::F64x2, Value::Simd(s)) => match **s {
            Simd::F64x2(v) => {
                let a = v.to_array();
                Some((a[0].to_bits() as i64, a[1].to_bits() as i64))
            }
            _ => None,
        },
        (SimdKind::I32x4, Value::Vector(lanes)) if lanes.len() == 4 => {
            let [Value::Int(a), Value::Int(b), Value::Int(c), Value::Int(d)] = lanes.as_slice() else {
                return None;
            };
            let lo = (*a as u32 as u64) | ((*b as u32 as u64) << 32);
            let hi = (*c as u32 as u64) | ((*d as u32 as u64) << 32);
            Some((lo as i64, hi as i64))
        }
        (SimdKind::I64x2, Value::Vector(lanes)) if lanes.len() == 2 => {
            let [Value::Int(a), Value::Int(b)] = lanes.as_slice() else {
                return None;
            };
            Some((*a, *b))
        }
        (SimdKind::F32x4, Value::Vector(lanes)) if lanes.len() == 4 => {
            let [Value::Float(a), Value::Float(b), Value::Float(c), Value::Float(d)] = lanes.as_slice() else {
                return None;
            };
            let lo = ((*a as f32).to_bits() as u64) | (((*b as f32).to_bits() as u64) << 32);
            let hi = ((*c as f32).to_bits() as u64) | (((*d as f32).to_bits() as u64) << 32);
            Some((lo as i64, hi as i64))
        }
        (SimdKind::F64x2, Value::Vector(lanes)) if lanes.len() == 2 => {
            let [Value::Float(a), Value::Float(b)] = lanes.as_slice() else {
                return None;
            };
            Some((a.to_bits() as i64, b.to_bits() as i64))
        }
        _ => None,
    }
}

/// Branch target stored inline in [`Bc::edges`]; moves live in [`Bc::moves`] / [`Bc::bmoves`].
#[derive(Clone, Copy)]
struct Edge {
    pc: u32,
    block: u32,
    moves_start: u32,
    moves_len: u16,
    bmoves_start: u32,
    bmoves_len: u16,
    back: bool,
    parallel: bool,
}

/// Call metadata stored in [`Bc::calls`]; arguments live in [`Bc::call_args`].
#[derive(Clone, Copy)]
struct CallData {
    site: u32,
    args_start: u32,
    args_len: u16,
    ret_lo: u16,
    ret_hi: u16,
}

/// Compact 16-byte hot bytecode instruction.
///
/// Only the hottest 64-bit integer, `f64`, memory, and branch ops live inline here so the
/// interpreter dispatch loop stays compact and register-resident; less common widths/ops go
/// through [`ExtraOp`].
#[derive(Clone, Copy)]
enum Op {
    Const { d: u16, v: i64 },
    Add64 { d: u16, a: u16, b: u16 },
    Sub64 { d: u16, a: u16, b: u16 },
    Mul64 { d: u16, a: u16, b: u16 },
    Add64Imm { d: u16, a: u16, imm: i32 },
    Sub64Imm { d: u16, a: u16, imm: i32 },
    Mul64Imm { d: u16, a: u16, imm: i32 },
    /// 64-bit integer division/remainder by a power of two (`2^shift`, `shift` in `1..=62`).
    DivPow2 { op: Dv, d: u16, a: u16, shift: u8 },
    And { d: u16, a: u16, b: u16 },
    Or { d: u16, a: u16, b: u16 },
    Xor { d: u16, a: u16, b: u16 },
    Cmp64 { pred: Pred, d: u16, a: u16, b: u16 },
    FAdd64 { d: u16, a: u16, b: u16 },
    FSub64 { d: u16, a: u16, b: u16 },
    FMul64 { d: u16, a: u16, b: u16 },
    FDiv64 { d: u16, a: u16, b: u16 },
    /// `(a * b) + c` in IEEE `f64` (exact two-step rounding, fused dispatch).
    FMulAdd64 { d: u16, a: u16, b: u16, c: u16 },
    Select { d: u16, c: u16, a: u16, b: u16 },
    Offset { d: u16, base: u16, count: u16, step: i32 },
    Load8 { d: u16, addr: u16 },
    Load64 { d: u16, addr: u16 },
    /// Load `u8` at `base + idx`.
    LoadIdx1 { d: u16, base: u16, idx: u16 },
    /// Load `i64`/`f64` at `base + idx * 8`.
    LoadIdx8 { d: u16, base: u16, idx: u16 },
    Store8 { v: u16, addr: u16 },
    Store64 { v: u16, addr: u16 },
    /// Store `u8` at `base + idx`.
    StoreIdx1 { v: u16, base: u16, idx: u16 },
    /// Store `i64`/`f64` at `base + idx * 8`.
    StoreIdx8 { v: u16, base: u16, idx: u16 },
    Copy1 { d: u16, s: u16 },
    /// Load two 64-bit fields (at byte offsets `0` and `off1`) into `d` and `d + 1`.
    LoadAgg2 { d: u16, addr: u16, off1: u16 },
    /// Store two 64-bit fields (`v` and `v + 1`) to byte offsets `0` and `off1`.
    StoreAgg2 { v: u16, addr: u16, off1: u16 },
    /// Zero-move jump (no edge table lookup; `back_block != NONE16` for back-edges).
    JmpFast { pc: u32, back_block: u16 },
    /// 1-move jump (inline move, no edge table lookup).
    Jmp1 { pc: u32, f0: u16, t0: u16, back_block: u16 },
    /// 2-move parallel-safe jump (inline moves, no edge table lookup).
    Jmp2 { pc: u32, f0: u16, t0: u16, f1: u16, t1: u16, back_block: u16 },
    Jmp(u32),
    JmpIf { c: u16, then: u32, otherwise: u32 },
    /// Fused 64-bit compare + direct conditional branch when both targets have no moves and no back-edges.
    Cmp64JmpIfFast { pred: Pred, a: u16, b: u16, then_pc: u32, else_pc: u32 },
    /// Specialized fused 64-bit compare + direct branch (eliminates inner `Pred` jump table).
    CmpEqJmpIfFast { a: u16, b: u16, then_pc: u32, else_pc: u32 },
    CmpNeJmpIfFast { a: u16, b: u16, then_pc: u32, else_pc: u32 },
    CmpSltJmpIfFast { a: u16, b: u16, then_pc: u32, else_pc: u32 },
    CmpSleJmpIfFast { a: u16, b: u16, then_pc: u32, else_pc: u32 },
    CmpSgtJmpIfFast { a: u16, b: u16, then_pc: u32, else_pc: u32 },
    CmpSgeJmpIfFast { a: u16, b: u16, then_pc: u32, else_pc: u32 },
    /// Fused 64-bit integer comparison + edge conditional branch.
    Cmp64JmpIf { pred: Pred, a: u16, b: u16, then: u32, otherwise: u32 },
    /// Specialized fused 64-bit compare + edge conditional branch.
    CmpEqJmpIf { a: u16, b: u16, then: u32, otherwise: u32 },
    CmpSltJmpIf { a: u16, b: u16, then: u32, otherwise: u32 },
    CmpSleJmpIf { a: u16, b: u16, then: u32, otherwise: u32 },
    CmpSgeJmpIf { a: u16, b: u16, then: u32, otherwise: u32 },
    Call(u32),
    Ret { src: u16, hi: u16 },
    /// Out-of-line cold instruction indexed into [`Bc::extra`].
    Extra(u32),
}

const _: () = assert!(std::mem::size_of::<Op>() == 16);

/// Less frequent or wide instructions kept out-of-line so [`Op`] stays 16 bytes and the dispatch
/// loop stays small.
enum ExtraOp {
    BinN { op: Bin, d: u16, a: u16, b: u16, bits: u32 },
    CmpN { pred: Pred, d: u16, a: u16, b: u16, bits: u32 },
    FCmp { pred: FPred, d: u16, a: u16, b: u16 },
    Float32 { op: FBin, d: u16, a: u16, b: u16 },
    Cast { signed: bool, from: u32, to: u32, d: u16, s: u16 },
    Load { d: u16, addr: u16, mem: Mem },
    Store { v: u16, addr: u16, mem: Mem },
    Copy { d: u16, s: u16, n: u16 },
    Shift { op: Sh, d: u16, a: u16, by: u32, bits: u32 },
    Div { op: Dv, d: u16, a: u16, y: i64, bits: u32 },
    OffsetWide { d: u16, base: u16, count: u16, step: i64 },
    Runtime { which: super::RuntimeFn, args: Box<[u16]>, ret: u16 },
    LoadAgg { addr: u16, d: u16, items: Box<[(u32, Mem)]>, extent: usize },
    StoreAgg { v: u16, addr: u16, items: Box<[(u32, Mem)]>, extent: usize },
    BSelect { d: u16, c: u16, a: u16, b: u16 },
    Slow { site: u32 },
    WConst { d: (u16, u16), v: u128 },
    WBin { op: Bin, d: (u16, u16), a: (u16, u16), b: (u16, u16), bits: u32 },
    WCmp { pred: Pred, d: u16, a: (u16, u16), b: (u16, u16), bits: u32 },
    WCast { signed: bool, d: (u16, u16), s: (u16, u16), from: u32, to: u32 },
    WShift { op: Sh, d: (u16, u16), a: (u16, u16), by: u32, bits: u32 },
    WDiv { op: Dv, d: (u16, u16), a: (u16, u16), y: u128, bits: u32 },
    FloatK { op: FBin, d: u16, a: u16, b: u16, kind: FloatKind },
    FRound { d: u16, s: u16, kind: FloatKind },
    IToF { signed: bool, d: u16, s: u16, bits: u32, kind: FloatKind },
    FToI { signed: bool, d: u16, s: u16, bits: u32 },
    /// Constant-size stack frame allocation (`llvm.alloca %const x T`): zeroed, 16-byte aligned.
    AllocaConst { d: u16, bytes: u32 },
    /// Dynamic-count stack frame allocation (`llvm.alloca %count x T`): zeroed, 16-byte aligned.
    Alloca { d: u16, count: u16, each: u32 },
    /// Unboxed 128-bit SIMD operations (vector slots occupy `(slot, slot + 1)`).
    SimdLoad128 { d: u16, addr: u16 },
    SimdStore128 { v: u16, addr: u16 },
    SimdSplat { kind: SimdKind, d: u16, scalar: u16 },
    SimdBin { kind: SimdKind, op: SimdBinOp, d: u16, a: u16, b: u16 },
    SimdFma { kind: SimdKind, d: u16, a: u16, b: u16, c: u16 },
    SimdReduceAdd { kind: SimdKind, d: u16, src: u16 },
}

/// An op delegated to its dialect.
struct SlowSite {
    op: OpId,
    block: u32,
    index: u32,
    operands: Vec<usize>,
    results: Vec<usize>,
}

/// Resolved call site metadata.
struct Site {
    name: Arc<str>,
    callable: Arc<Callable>,
    /// Not owning, as a function that calls itself would keep its own code alive (see [`Vm::keep_bc`]).
    bc: OnceLock<Weak<Bc>>,
}

pub(super) struct Bc {
    ops: Vec<Op>,
    edges: Vec<Edge>,
    moves: Vec<(u16, u16)>,
    bmoves: Vec<(u16, u16)>,
    calls: Vec<CallData>,
    call_args: Vec<(u16, u16)>,
    extra: Vec<ExtraOp>,
    /// Words per frame.
    slots: usize,
    params: Vec<Param>,
    /// True when every parameter is a single 64-bit word (Int/Float).
    all_scalar_params: bool,
    /// True when the return value (if any) is a single 64-bit word.
    scalar_ret: bool,
    ret: Option<Ty>,
    ty: Vec<Ty>,
    hi: Vec<u32>,
    blocks: usize,
    narrow: usize,
    nboxed: usize,
    slow: Vec<SlowSite>,
    aggs: Vec<Shape>,
    origin: Vec<(u32, u32)>,
    sites: Vec<Site>,
    name: Arc<str>,
    unit: Arc<Unit>,
    func: OpId,
    code: Arc<code::FuncCode>,
    uses_stack: bool,
    #[cfg(not(debug_assertions))]
    direct: OnceLock<direct_threaded::DirectStream>,
    #[cfg(all(
        not(debug_assertions),
        unix,
        any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "riscv64")
    ))]
    jit: OnceLock<Option<dark_lang_jit_asm::ExecMem>>,
}

/// One activation frame on the bytecode stack.
struct Frame {
    bc: *const Bc,
    pc: usize,
    base: usize,
    bbase: usize,
    ret_lo: u16,
    ret_hi: u16,
    back: Option<Box<[u32]>>,
    hot: bool,
    /// Releases this frame's `llvm.alloca` bump checkpoint on drop (LIFO via [`FrameStack`]).
    _allocas: Option<crate::vm::Frame>,
}

/// LIFO stack of bytecode activation frames so stack-arena checkpoints always unwind in reverse
/// order even on early returns or runtime traps.
struct FrameStack(Vec<Frame>);

impl std::ops::Deref for FrameStack {
    type Target = Vec<Frame>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for FrameStack {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for FrameStack {
    fn drop(&mut self) {
        while self.0.pop().is_some() {}
    }
}

struct Tentative {
    code: Arc<code::FuncCode>,
    built: Option<Arc<Bc>>,
    assumed: bool,
}

thread_local! {
    static BUILDING: std::cell::RefCell<Vec<FuncId>> = const { std::cell::RefCell::new(Vec::new()) };
    static TENTATIVE: std::cell::RefCell<Vec<Tentative>> = const { std::cell::RefCell::new(Vec::new()) };
    static ASSUMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

mod build;
#[cfg(not(debug_assertions))]
mod direct_threaded;
mod exec;
#[cfg(all(
    not(debug_assertions),
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "riscv64")
))]
mod jit;
#[cfg(not(debug_assertions))]
mod threaded;

impl Bc {
    fn read(&self, slot: usize, r: *const i64, boxed: &[Value]) -> Value {
        // SAFETY: every slot a function names is inside its frame.
        let word = |i: usize| unsafe { *r.add(i) };
        let hi = self.hi[slot] as usize;
        match self.ty[slot] {
            Ty::Boxed => boxed[hi].clone(),
            Ty::Agg(n) => self.aggs[n as usize].unflatten(&mut (hi..).map(word)),
            Ty::Simd128(kind) => simd128_from_words(kind, word(hi), word(hi + 1)),
            t => value_from(word(slot), if self.hi[slot] != NONE { word(hi) } else { 0 }, t),
        }
    }

    fn write(&self, slot: usize, v: Value, r: *mut i64, boxed: &mut [Value]) -> bool {
        let hi = self.hi[slot] as usize;
        let put = |i: usize, w: i64| {
            // SAFETY: every slot a function names is inside its frame.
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
            Ty::Simd128(kind) => {
                let Some((lo, high)) = words_from_simd128(kind, &v) else {
                    return false;
                };
                put(hi, lo);
                put(hi + 1, high);
            }
            t => {
                let Some((lo, high)) = words_of(&v, t) else {
                    return false;
                };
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
    /// Builds (once) the bytecode for `callable` if it qualifies.
    pub(super) fn bc_for(&self, callable: &Arc<Callable>) -> Option<Arc<Bc>> {
        let Callable::Ir { unit, op, id, code, .. } = &**callable else {
            return None;
        };
        let fc = self.function_code(unit, *op, code).ok()?;
        if let Some(done) = fc.bc.get() {
            return done.as_ref().and_then(Weak::upgrade);
        }
        if let Some(t) = TENTATIVE.with(|t| {
            t.borrow()
                .iter()
                .find(|t| Arc::ptr_eq(&t.code, &fc))
                .map(|t| t.built.clone())
        }) {
            return t;
        }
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
            if built.is_none() {
                for entry in t.iter_mut().skip(waiting).filter(|e| e.assumed) {
                    entry.built = None;
                }
            }
            if outermost {
                for entry in t.drain(..) {
                    entry.code.bc.get_or_init(|| self.keep_bc(entry.built));
                }
            } else {
                t.push(Tentative {
                    code: fc.clone(),
                    built: built.clone(),
                    assumed,
                });
            }
        });
        if outermost {
            fc.bc.get_or_init(|| self.keep_bc(built)).as_ref().and_then(Weak::upgrade)
        } else {
            built
        }
    }

    /// Makes the VM the owner of `built`: it lives as long as the VM, and functions and call sites only point at it.
    fn keep_bc(&self, built: Option<Arc<Bc>>) -> Option<Weak<Bc>> {
        built.map(|bc| {
            let weak = Arc::downgrade(&bc);
            self.inner.compiled.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(bc);
            weak
        })
    }

    pub(super) fn callee_ok(&self, callable: &Arc<Callable>) -> bool {
        if let Callable::Ir { id, .. } = &**callable {
            if BUILDING.with(|b| b.borrow().contains(id)) {
                ASSUMED.with(|a| a.set(true));
                return true;
            }
        }
        self.bc_for(callable).is_some()
    }

    /// Runs `bc` with `args` if the bytecode engine can handle the call right now;
    /// returns `None` when a debugger is active or arguments do not match.
    pub(super) fn run_bc(&self, bc: &Arc<Bc>, args: &[Value]) -> Option<Result<Value, String>> {
        if self.inner.debugging.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        if args.len() != bc.params.len() {
            return None;
        }
        for (v, p) in args.iter().zip(&bc.params) {
            match p.ty {
                Ty::Agg(n) => bc.aggs[n as usize].flatten(v, &mut Vec::new())?,
                Ty::Simd128(k) => {
                    words_from_simd128(k, v)?;
                }
                t => {
                    words_of(v, t)?;
                }
            }
        }
        Some(self.exec_bc(bc, args))
    }

    /// Whether `name` qualifies for the bytecode interpreter.
    pub fn runs_on_bytecode(&self, name: &str) -> bool {
        self.inner
            .functions
            .get(name)
            .map(|c| c.clone())
            .is_some_and(|c| self.bc_for(&c).is_some())
    }

    /// Whether `name` has compiled to native baseline JIT code (release Unix builds).
    pub fn runs_on_jit(&self, name: &str) -> bool {
        #[cfg(all(
            not(debug_assertions),
            any(
                all(target_arch = "aarch64", unix),
                all(target_arch = "x86_64", unix),
                all(target_arch = "riscv64", unix),
            )
        ))]
        {
            self.inner
                .functions
                .get(name)
                .map(|c| c.clone())
                .and_then(|c| self.bc_for(&c))
                .is_some_and(|bc| bc.jit.get().is_some_and(Option::is_some))
        }
        #[cfg(not(all(
            not(debug_assertions),
            any(
                all(target_arch = "aarch64", unix),
                all(target_arch = "x86_64", unix),
                all(target_arch = "riscv64", unix),
            )
        )))]
        {
            let _ = name;
            false
        }
    }
}
