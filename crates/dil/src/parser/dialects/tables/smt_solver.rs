//! The decision procedure of `smt`: terms (hash-consed), a bit-blasting encoder and the SAT solver of [`super::smt_sat`].
//!
//! What it decides, and what it answers `unknown` to:
//!
//! * Booleans, bit-vectors of any width (add, mul, divisions, shifts, concat/extract/repeat, comparisons), `ite`, `eq`/`distinct`: bit-blasted to CNF, exact.
//! * Uninterpreted functions and arrays: functions by Ackermann's reduction (an application is a fresh value, equal arguments give equal values), arrays as
//!   functions from the index with `store` as a functional update; equality of arrays (and `broadcast` under it) is pointwise over a finite index sort of at
//!   most 256 values. Arrays indexed by `Int` take part in everything but equality.
//! * Quantifiers: expanded over the values of the bound variables, which must be `Bool` or a bit-vector of at most 12 bits and at most 4096 combinations in all.
//! * `Int`: two's complement of exactly the width a value needs (no overflow), linear and non-linear products alike, `div`/`mod` by a non-zero constant.
//!   A declared `Int` whose top-level assertions give it a lower and an upper bound (`0 <= x`, `x < 10`, `x = 3`) is exact on that range, and so complete. An
//!   `Int` with no such bounds is searched in 8 then 20 bits: a model found is a model (`sat`); no model in those bits is `unsat` only when the Boolean
//!   abstraction (every comparison of integers a free proposition) is itself unsat, otherwise `unknown`.
//! * `unknown` also for: `div`/`mod` by a non-constant or zero, a quantifier over `Int` or an array, equality of arrays with an `Int` or large index, a constant
//!   wider than 128 bits, and a search that runs past its budget of conflicts or of work.

use std::collections::{HashMap, HashSet};

use super::smt_poly::Polys;
use super::smt_sat::Sat;
use crate::parser::analysis::ranges::Arith;

pub type T = u32;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Sort {
    Bool,
    Int,
    Bv(u32),
    Array(Box<Sort>, Box<Sort>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BvBin {
    Add,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    Lshr,
    Ashr,
    Udiv,
    Urem,
    Sdiv,
    Srem,
    Smod,
    Concat,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Node {
    BoolC(bool),
    IntC(i128),
    BvC(u32, u128),
    Var(u32, Sort),
    Bound(u32, Sort),
    /// An application of the declared function `.0`.
    App(u32, Vec<T>),
    Not(T),
    And(Vec<T>),
    Or(Vec<T>),
    Xor(Vec<T>),
    Implies(T, T),
    Eq(Vec<T>),
    Distinct(Vec<T>),
    Ite(T, T, T),
    Bv(BvBin, T, T),
    BvNeg(T),
    BvNot(T),
    Extract(T, u32, u32),
    Repeat(T, u32),
    /// Predicates by number: slt 0, sle 1, sgt 2, sge 3, ult 4, ule 5, ugt 6, uge 7.
    BvCmp(u8, T, T),
    /// lt 0, le 1, gt 2, ge 3.
    IntCmp(u8, T, T),
    Bv2Int(T, bool),
    Int2Bv(T, u32),
    IntAdd(Vec<T>),
    IntSub(T, T),
    IntMul(Vec<T>),
    IntDiv(T, T),
    IntMod(T, T),
    IntAbs(T),
    Select(T, T),
    Store(T, T, T),
    /// The value at every index of an array whose index sort is `.1`.
    Broadcast(T, Sort),
    Quant { forall: bool, vars: Vec<(u32, Sort)>, body: T },
    /// Something the procedure does not know: any answer that needs it is `unknown`.
    Unsupported,
}

impl Node {
    /// Adds the terms this one is made of.
    pub fn parts(&self, out: &mut Vec<T>) {
        match self {
            Node::BoolC(_) | Node::IntC(_) | Node::BvC(..) | Node::Var(..) | Node::Bound(..) | Node::Unsupported => {}
            Node::App(_, items) | Node::And(items) | Node::Or(items) | Node::Xor(items) | Node::Eq(items) | Node::Distinct(items) | Node::IntAdd(items) | Node::IntMul(items) => {
                out.extend_from_slice(items)
            }
            Node::Not(a) | Node::BvNeg(a) | Node::BvNot(a) | Node::Extract(a, ..) | Node::Repeat(a, _) | Node::Bv2Int(a, _) | Node::Int2Bv(a, _) | Node::IntAbs(a) | Node::Broadcast(a, _) => {
                out.push(*a)
            }
            Node::Implies(a, b) | Node::Bv(_, a, b) | Node::BvCmp(_, a, b) | Node::IntCmp(_, a, b) | Node::IntSub(a, b) | Node::IntDiv(a, b) | Node::IntMod(a, b) | Node::Select(a, b) => {
                out.extend([*a, *b])
            }
            Node::Ite(a, b, c) | Node::Store(a, b, c) => out.extend([*a, *b, *c]),
            Node::Quant { body, .. } => out.push(*body),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Sat,
    Unsat,
    Unknown,
}

#[derive(Default)]
pub struct Store {
    nodes: Vec<Node>,
    index: HashMap<Node, T>,
    /// The declared functions: domain and range.
    pub funcs: Vec<(Vec<Sort>, Sort)>,
    next_var: u32,
}

impl Store {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, node: Node) -> T {
        if let Some(&t) = self.index.get(&node) {
            return t;
        }
        let t = self.nodes.len() as T;
        self.nodes.push(node.clone());
        self.index.insert(node, t);
        t
    }

    pub fn fresh_id(&mut self) -> u32 {
        self.next_var += 1;
        self.next_var
    }

    /// A new declared constant (never equal to another declaration by identity).
    pub fn var(&mut self, sort: Sort) -> T {
        let id = self.fresh_id();
        self.add(Node::Var(id, sort))
    }

    pub fn declare_func(&mut self, domain: Vec<Sort>, range: Sort) -> u32 {
        self.funcs.push((domain, range));
        (self.funcs.len() - 1) as u32
    }

    /// `t`, a bit-vector of `from` bits, at `to`: cut, or widened by its sign or by zeros.
    pub fn extend(&mut self, t: T, from: u32, to: u32, signed: bool) -> T {
        if to <= from {
            return if to == from { t } else { self.add(Node::Extract(t, 0, to)) };
        }
        let high = if signed {
            let sign = self.add(Node::Extract(t, from - 1, 1));
            self.add(Node::Repeat(sign, to - from))
        } else {
            self.add(Node::BvC(to - from, 0))
        };
        self.add(Node::Bv(BvBin::Concat, high, t))
    }

    /// Whether `a op b`, on numbers of `width` bits read as signed or unsigned, leaves the width: worked out wide enough to
    /// hold it, it is not what the width keeps of it.
    pub fn overflows(&mut self, op: Arith, signed: bool, width: u32, a: T, b: T) -> T {
        // (an unsigned subtraction overflows when it goes below zero)
        if op == Arith::Sub && !signed {
            return self.add(Node::BvCmp(4, a, b));
        }
        let wide = width + if op == Arith::Mul { width } else { 1 };
        let (x, y) = (self.extend(a, width, wide, signed), self.extend(b, width, wide, signed));
        let exact = match op {
            Arith::Add => self.add(Node::Bv(BvBin::Add, x, y)),
            Arith::Sub => {
                let y = self.add(Node::BvNeg(y));
                self.add(Node::Bv(BvBin::Add, x, y))
            }
            Arith::Mul => self.add(Node::Bv(BvBin::Mul, x, y)),
        };
        let low = self.add(Node::Extract(exact, 0, width));
        let back = self.extend(low, width, wide, signed);
        self.add(Node::Distinct(vec![exact, back]))
    }

    /// How many terms there are: they are numbered from 0.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn node(&self, t: T) -> &Node {
        &self.nodes[t as usize]
    }

    /// Whether the assertions are satisfiable together.
    pub fn check(&self, assertions: &[T]) -> Verdict {
        self.solve(assertions, &[]).0
    }

    /// [`Store::check`], and where the answer is `Sat` the values of `wanted` (Booleans, or bit-vectors of up to 128 bits) in
    /// one assignment that satisfies the assertions; `None` for a term of another sort, or one computed that they do not use.
    pub fn solve(&self, assertions: &[T], wanted: &[T]) -> (Verdict, Vec<Option<u128>>) {
        let none = |verdict| (verdict, Vec::new());
        // the top-level conjuncts
        let mut flat: Vec<T> = Vec::new();
        let mut work: Vec<T> = assertions.to_vec();
        while let Some(t) = work.pop() {
            match self.node(t) {
                Node::And(items) => work.extend(items.iter().copied()),
                Node::BoolC(true) => {}
                _ => flat.push(t),
            }
        }
        flat.sort_unstable();
        flat.dedup();
        let mut bounds: HashMap<u32, (Option<i128>, Option<i128>)> = HashMap::new();
        for &t in &flat {
            self.note_bounds(t, &mut bounds);
        }
        if bounds.values().any(|(lo, hi)| matches!((lo, hi), (Some(l), Some(h)) if l > h)) {
            return none(Verdict::Unsat);
        }
        for width in [8u32, 20] {
            let mut enc = Enc::new(self, &bounds, width, false);
            enc.assert_all(&flat);
            if enc.unsupported {
                return none(Verdict::Unknown);
            }
            match enc.sat.solve(300_000) {
                None => return none(Verdict::Unknown),
                Some(true) => return (Verdict::Sat, wanted.iter().map(|&t| enc.value(t)).collect()),
                Some(false) if !enc.approx => return none(Verdict::Unsat),
                Some(false) => {}
            }
        }
        // no model in the widths tried: unsat only if the abstraction says so
        let mut enc = Enc::new(self, &bounds, 8, true);
        enc.assert_all(&flat);
        if enc.unsupported {
            return none(Verdict::Unknown);
        }
        match enc.sat.solve(300_000) {
            Some(false) => none(Verdict::Unsat),
            _ => none(Verdict::Unknown),
        }
    }

    /// Bounds on declared integers that a top-level assertion gives.
    fn note_bounds(&self, t: T, out: &mut HashMap<u32, (Option<i128>, Option<i128>)>) {
        let mut raise = |id: u32, lo: Option<i128>, hi: Option<i128>| {
            let e = out.entry(id).or_insert((None, None));
            if let Some(l) = lo {
                e.0 = Some(e.0.map_or(l, |o| o.max(l)));
            }
            if let Some(h) = hi {
                e.1 = Some(e.1.map_or(h, |o| o.min(h)));
            }
        };
        match self.node(t) {
            Node::Not(inner) => {
                if let Node::IntCmp(p, a, b) = self.node(*inner) {
                    let flipped = match p {
                        0 => 3,
                        1 => 2,
                        2 => 1,
                        _ => 0,
                    };
                    let (c, d) = (self.node(*a).clone(), self.node(*b).clone());
                    Self::cmp_bound(flipped, &c, &d, &mut raise);
                }
            }
            Node::IntCmp(p, a, b) => {
                let c = self.node(*a).clone();
                let d = self.node(*b).clone();
                Self::cmp_bound(*p, &c, &d, &mut raise);
            }
            Node::Eq(items) if items.len() == 2 => {
                if let (Node::Var(id, Sort::Int), Node::IntC(c)) | (Node::IntC(c), Node::Var(id, Sort::Int)) =
                    (self.node(items[0]), self.node(items[1]))
                {
                    raise(*id, Some(*c), Some(*c));
                }
            }
            _ => {}
        }
    }

    fn cmp_bound(p: u8, a: &Node, b: &Node, raise: &mut impl FnMut(u32, Option<i128>, Option<i128>)) {
        match (a, b) {
            (Node::Var(id, Sort::Int), Node::IntC(c)) => match p {
                0 => raise(*id, None, Some(c - 1)),
                1 => raise(*id, None, Some(*c)),
                2 => raise(*id, Some(c + 1), None),
                _ => raise(*id, Some(*c), None),
            },
            (Node::IntC(c), Node::Var(id, Sort::Int)) => match p {
                0 => raise(*id, Some(c + 1), None),
                1 => raise(*id, Some(*c), None),
                2 => raise(*id, None, Some(c - 1)),
                _ => raise(*id, None, Some(*c)),
            },
            _ => {}
        }
    }
}

/// Questions asked one after another of one [`Store`] of Bools and bit-vectors: the circuit of a term is built the first time a
/// question holds it, and serves every one after, as does what a search learnt on the way.
#[derive(Default)]
pub struct Session {
    sat: Sat,
    memo: HashMap<T, Val>,
    gates: HashMap<(u8, i32, i32, i32), i32>,
    polys: Polys,
    dividers: Vec<(Vec<i32>, Vec<i32>, Vec<i32>)>,
    vars: HashMap<u32, Val>,
    /// A term was met that has no circuit: nothing is shown from here on.
    broken: bool,
}

impl Session {
    /// Whether the assertions, Bools, are shown to have no values together, within a budget of `conflicts` and of `work`: for
    /// a caller that would rather not know than wait.
    pub fn refutes(&mut self, store: &Store, assertions: &[T], conflicts: u64, work: u64) -> bool {
        if self.broken {
            return false;
        }
        let bounds = HashMap::new();
        let mut enc = Enc::new(store, &bounds, 8, false);
        self.swap(&mut enc);
        enc.encode_below(assertions);
        let assumed: Vec<i32> = assertions.iter().map(|&t| enc.lit(t)).collect();
        self.broken = enc.unsupported || enc.approx;
        enc.sat.limit = work;
        let refuted = !self.broken && enc.sat.solve_assuming(&assumed, conflicts) == Some(false);
        self.swap(&mut enc);
        refuted
    }

    /// Lends what is kept to an encoder, or takes it back.
    fn swap(&mut self, enc: &mut Enc<'_>) {
        std::mem::swap(&mut self.sat, &mut enc.sat);
        std::mem::swap(&mut self.memo, &mut enc.memo);
        std::mem::swap(&mut self.gates, &mut enc.gates);
        std::mem::swap(&mut self.polys, &mut enc.polys);
        std::mem::swap(&mut self.dividers, &mut enc.dividers);
        std::mem::swap(&mut self.vars, &mut enc.vars);
    }
}

const TRUE: i32 = 1;
const FALSE: i32 = -1;

#[derive(Clone)]
enum Arr {
    Base { id: u32, index: Sort, elem: Sort },
    Store(std::rc::Rc<Arr>, Box<Val>, Box<Val>),
    Const(Box<Val>, Sort),
    Ite(i32, std::rc::Rc<Arr>, std::rc::Rc<Arr>),
}

#[derive(Clone)]
enum Val {
    B(i32),
    /// Bit-vector, least significant bit first.
    Bits(Vec<i32>),
    /// Integer, two's complement, least significant bit first, at least one bit.
    Z(Vec<i32>),
    A(std::rc::Rc<Arr>),
}

struct Enc<'a> {
    st: &'a Store,
    sat: Sat,
    width: u32,
    bounds: &'a HashMap<u32, (Option<i128>, Option<i128>)>,
    abstract_int: bool,
    env: Vec<(u32, Val)>,
    memo: HashMap<T, Val>,
    /// The gates already made, by kind and inputs: the same circuit asked twice is one.
    gates: HashMap<(u8, i32, i32, i32), i32>,
    /// The terms as polynomials, which decides some equalities without their circuits.
    polys: Polys,
    /// The dividers made: dividend, divisor and quotient.
    dividers: Vec<(Vec<i32>, Vec<i32>, Vec<i32>)>,
    vars: HashMap<u32, Val>,
    apps: HashMap<(bool, u32), Vec<(Vec<Val>, Val)>>,
    unsupported: bool,
    /// An integer was left without bounds: a refutation proves nothing.
    approx: bool,
    ackermann_done: bool,
    generated: u32,
}

impl<'a> Enc<'a> {
    fn new(st: &'a Store, bounds: &'a HashMap<u32, (Option<i128>, Option<i128>)>, width: u32, abstract_int: bool) -> Self {
        Enc {
            st,
            sat: Sat::new(),
            width,
            bounds,
            abstract_int,
            env: Vec::new(),
            memo: HashMap::new(),
            gates: HashMap::new(),
            polys: Polys::default(),
            dividers: Vec::new(),
            vars: HashMap::new(),
            apps: HashMap::new(),
            unsupported: false,
            approx: false,
            ackermann_done: false,
            generated: 0,
        }
    }

    /// Asserts the conjuncts; false when one is the constant false.
    fn assert_all(&mut self, flat: &[T]) -> bool {
        self.encode_below(flat);
        let mut ok = true;
        for &t in flat {
            let v = self.encode(t);
            match v {
                Val::B(l) => {
                    if l == FALSE {
                        ok = false;
                    }
                    self.sat.add_clause(&[l]);
                }
                _ => self.unsupported = true,
            }
        }
        self.ackermann();
        ok
    }

    /// The value of `t` in the assignment found. A declared constant the circuit never reached may be anything: zero.
    fn value(&self, t: T) -> Option<u128> {
        let set = |l: i32| self.sat.is_true(l);
        match self.memo.get(&t) {
            Some(Val::B(l)) => Some(u128::from(set(*l))),
            Some(Val::Bits(bits)) if bits.len() <= 128 => Some(bits.iter().rev().fold(0, |n, &l| (n << 1) | u128::from(set(l)))),
            Some(_) => None,
            None => matches!(self.st.node(t), Node::Var(_, Sort::Bool | Sort::Bv(_))).then_some(0),
        }
    }

    // ---- the order of encoding ----

    /// Encodes every term under `roots`, each after its parts, so that encoding one never goes deeper than one step: a long
    /// chain of terms would else run the thread out of stack. (Not under a quantifier, whose body means something else for
    /// each value of its variables.)
    fn encode_below(&mut self, roots: &[T]) {
        let mut reached = HashSet::new();
        let mut work = roots.to_vec();
        while let Some(t) = work.pop() {
            // (one already built has its parts built too)
            if self.memo.contains_key(&t) || !reached.insert(t) {
                continue;
            }
            if matches!(self.st.node(t), Node::Quant { .. }) {
                return;
            }
            self.st.node(t).parts(&mut work);
        }
        // (a term is added after its parts, so in number order)
        let mut reached: Vec<T> = reached.into_iter().collect();
        reached.sort_unstable();
        for t in reached {
            self.encode(t);
        }
    }

    // ---- gates ----

    fn var(&mut self) -> i32 {
        self.sat.new_var()
    }

    fn and2(&mut self, a: i32, b: i32) -> i32 {
        if a == FALSE || b == FALSE || a == -b {
            return FALSE;
        }
        if a == TRUE || a == b {
            return b;
        }
        if b == TRUE {
            return a;
        }
        let key = (0, a.min(b), a.max(b), 0);
        if let Some(&o) = self.gates.get(&key) {
            return o;
        }
        let o = self.var();
        self.gates.insert(key, o);
        self.sat.add_clause(&[-o, a]);
        self.sat.add_clause(&[-o, b]);
        self.sat.add_clause(&[o, -a, -b]);
        o
    }

    fn or2(&mut self, a: i32, b: i32) -> i32 {
        -self.and2(-a, -b)
    }

    fn xor2(&mut self, a: i32, b: i32) -> i32 {
        if a == FALSE {
            return b;
        }
        if b == FALSE {
            return a;
        }
        if a == TRUE {
            return -b;
        }
        if b == TRUE {
            return -a;
        }
        if a == b {
            return FALSE;
        }
        if a == -b {
            return TRUE;
        }
        // (a negated input negates the result: one gate for all four)
        let sign = if (a < 0) != (b < 0) { -1 } else { 1 };
        let (a, b) = (a.abs().min(b.abs()), a.abs().max(b.abs()));
        let key = (1, a, b, 0);
        if let Some(&o) = self.gates.get(&key) {
            return sign * o;
        }
        let o = self.var();
        self.gates.insert(key, o);
        self.sat.add_clause(&[-o, a, b]);
        self.sat.add_clause(&[-o, -a, -b]);
        self.sat.add_clause(&[o, -a, b]);
        self.sat.add_clause(&[o, a, -b]);
        sign * o
    }

    fn mux(&mut self, c: i32, t: i32, e: i32) -> i32 {
        if c == TRUE {
            return t;
        }
        if c == FALSE {
            return e;
        }
        if t == e {
            return t;
        }
        let key = (2, c, t, e);
        if let Some(&o) = self.gates.get(&key) {
            return o;
        }
        let o = self.var();
        self.gates.insert(key, o);
        self.sat.add_clause(&[-c, -t, o]);
        self.sat.add_clause(&[-c, t, -o]);
        self.sat.add_clause(&[c, -e, o]);
        self.sat.add_clause(&[c, e, -o]);
        o
    }

    fn and_all(&mut self, items: &[i32]) -> i32 {
        let mut acc = TRUE;
        for &l in items {
            acc = self.and2(acc, l);
        }
        acc
    }

    fn or_all(&mut self, items: &[i32]) -> i32 {
        let mut acc = FALSE;
        for &l in items {
            acc = self.or2(acc, l);
        }
        acc
    }

    // ---- bit vectors ----

    fn bits_const(width: u32, value: u128) -> Vec<i32> {
        (0..width).map(|i| if i < 128 && (value >> i) & 1 == 1 { TRUE } else { FALSE }).collect()
    }

    fn full_add(&mut self, a: i32, b: i32, c: i32) -> (i32, i32) {
        let x = self.xor2(a, b);
        let s = self.xor2(x, c);
        let ab = self.and2(a, b);
        let xc = self.and2(x, c);
        (s, self.or2(ab, xc))
    }

    /// `a + b + carry` in `a.len()` bits (the carry out is dropped unless asked for).
    fn add_bits(&mut self, a: &[i32], b: &[i32], carry: i32) -> (Vec<i32>, i32) {
        let mut out = Vec::with_capacity(a.len());
        let mut c = carry;
        for i in 0..a.len() {
            let (s, k) = self.full_add(a[i], b[i], c);
            out.push(s);
            c = k;
        }
        (out, c)
    }

    fn not_bits(a: &[i32]) -> Vec<i32> {
        a.iter().map(|&l| -l).collect()
    }

    fn neg_bits(&mut self, a: &[i32]) -> Vec<i32> {
        let zero = vec![FALSE; a.len()];
        self.add_bits(&zero, &Self::not_bits(a), TRUE).0
    }

    fn sub_bits(&mut self, a: &[i32], b: &[i32]) -> Vec<i32> {
        self.add_bits(a, &Self::not_bits(b), TRUE).0
    }

    fn mul_bits(&mut self, a: &[i32], b: &[i32]) -> Vec<i32> {
        let n = a.len();
        // a row is made for each bit of `b`: none where the bit is known to be clear
        let known = |bits: &[i32]| bits.iter().filter(|&&l| l == TRUE || l == FALSE).count();
        let (a, b) = if known(a) > known(b) { (b, a) } else { (a, b) };
        let mut acc = vec![FALSE; n];
        for i in 0..n {
            if b[i] == FALSE {
                continue;
            }
            let mut row = vec![FALSE; n];
            for j in i..n {
                row[j] = self.and2(a[j - i], b[i]);
            }
            acc = self.add_bits(&acc, &row, FALSE).0;
        }
        self.a_product_is_no_smaller(a, b, &acc);
        acc
    }

    /// Whether two bit-vector terms are equal for all values or for none, as far as their polynomials show.
    fn equal_by_form(&mut self, a: T, b: T) -> Option<bool> {
        let width = |enc: &Self, t: T| match enc.memo.get(&t) {
            Some(Val::Bits(bits)) => Some(bits.len()),
            _ => None,
        };
        let (of_a, of_b) = (width(self, a)?, width(self, b)?);
        if of_a != of_b {
            return None;
        }
        self.polys.equal(self.st, of_a as u32, a, b)
    }

    /// `(x / y) * y` is `x - x % y` for every value, by zero too: told to the solver as that, which compares with `x` without
    /// a multiplier.
    fn quotient_times_divisor(&mut self, a: T, b: T) -> Option<Vec<i32>> {
        for (quotient, divisor) in [(a, b), (b, a)] {
            if let &Node::Bv(BvBin::Udiv, x, y) = self.st.node(quotient)
                && y == divisor
            {
                let (x, y) = (self.bits(x), self.bits(y));
                let remainder = self.udivrem(&x, &y).1;
                return Some(self.sub_bits(&x, &remainder));
            }
        }
        None
    }

    /// `(x * y) / y` is `x` where `x * y` does not wrap and `y` is not zero.
    fn a_product_divided(&mut self, dividend: T, divisor: &[i32], quotient: &[i32]) {
        let &Node::Bv(BvBin::Mul, a, b) = self.st.node(dividend) else { return };
        let (first, second) = (self.bits(a), self.bits(b));
        for (x, y) in [(&first, &second), (&second, &first)] {
            if y.as_slice() != divisor {
                continue;
            }
            let n = x.len();
            let wide = |bits: &[i32]| bits.iter().copied().chain(std::iter::repeat_n(FALSE, n)).collect::<Vec<_>>();
            let product = self.mul_bits(&wide(x), &wide(y));
            let wraps = self.or_all(&product[n..]);
            let zero = self.eq_bits(y, &vec![FALSE; n]);
            let same = self.eq_bits(quotient, x);
            self.sat.add_clause(&[wraps, zero, same]);
            return;
        }
    }

    /// What a product that cannot wrap is at least: either factor, where the other is not zero. A search does not find this in
    /// a wide multiplier.
    fn a_product_is_no_smaller(&mut self, a: &[i32], b: &[i32], product: &[i32]) {
        let clear = |bits: &[i32]| bits.iter().rev().take_while(|&&l| l == FALSE).count();
        if clear(a) + clear(b) < a.len() {
            return;
        }
        for (factor, other) in [(a, b), (b, a)] {
            let zero = self.eq_bits(other, &vec![FALSE; other.len()]);
            let below = self.ult(product, factor);
            self.sat.add_clause(&[zero, -below]);
        }
    }

    /// Division is monotonic: a larger dividend gives no smaller a quotient, a larger divisor no larger a one. Told of each
    /// pair of dividers that share the other number.
    fn quotients_are_ordered(&mut self, a: &[i32], b: &[i32], q: &[i32]) {
        const PAIRED: usize = 8;
        for i in 0..self.dividers.len().min(PAIRED) {
            let (c, d, p) = self.dividers[i].clone();
            if d == b {
                for (low, high, low_q, high_q) in [(a, c.as_slice(), q, p.as_slice()), (c.as_slice(), a, p.as_slice(), q)] {
                    let zero = self.eq_bits(b, &vec![FALSE; b.len()]);
                    let (larger, out_of_order) = (self.ult(high, low), self.ult(high_q, low_q));
                    self.sat.add_clause(&[zero, larger, -out_of_order]);
                }
            } else if c == a {
                for (small, large, small_q, large_q) in [(b, d.as_slice(), q, p.as_slice()), (d.as_slice(), b, p.as_slice(), q)] {
                    let zero = self.eq_bits(small, &vec![FALSE; small.len()]);
                    let (larger, out_of_order) = (self.ult(large, small), self.ult(small_q, large_q));
                    self.sat.add_clause(&[zero, larger, -out_of_order]);
                }
            }
        }
        self.dividers.push((a.to_vec(), b.to_vec(), q.to_vec()));
    }

    fn mux_bits(&mut self, c: i32, t: &[i32], e: &[i32]) -> Vec<i32> {
        t.iter().zip(e).map(|(&x, &y)| self.mux(c, x, y)).collect()
    }

    fn eq_bits(&mut self, a: &[i32], b: &[i32]) -> i32 {
        let eqs: Vec<i32> = a.iter().zip(b).map(|(&x, &y)| -self.xor2(x, y)).collect();
        self.and_all(&eqs)
    }

    /// `a < b` unsigned.
    fn ult(&mut self, a: &[i32], b: &[i32]) -> i32 {
        let mut lt = FALSE;
        for i in 0..a.len() {
            // from the least significant bit up: the higher bit decides unless equal
            let eq = -self.xor2(a[i], b[i]);
            let here = self.and2(-a[i], b[i]);
            lt = self.mux(eq, lt, here);
        }
        lt
    }

    fn slt(&mut self, a: &[i32], b: &[i32]) -> i32 {
        let mut x = a.to_vec();
        let mut y = b.to_vec();
        let n = a.len();
        x[n - 1] = -x[n - 1];
        y[n - 1] = -y[n - 1];
        self.ult(&x, &y)
    }

    fn udivrem(&mut self, a: &[i32], b: &[i32]) -> (Vec<i32>, Vec<i32>) {
        let n = a.len();
        // by a power of two, the bits only move
        let mut set = b.iter().enumerate().filter(|&(_, &l)| l != FALSE);
        if let (Some((by, &TRUE)), None) = (set.next(), set.next()) {
            let q = (0..n).map(|i| a.get(i + by).copied().unwrap_or(FALSE)).collect();
            let r = (0..n).map(|i| if i < by { a[i] } else { FALSE }).collect();
            return (q, r);
        }
        let mut rem = vec![FALSE; n + 1];
        let mut q = vec![FALSE; n];
        let mut b1 = b.to_vec();
        b1.push(FALSE);
        for i in (0..n).rev() {
            let mut shifted = vec![a[i]];
            shifted.extend_from_slice(&rem[..n]);
            let lt = self.ult(&shifted, &b1);
            let diff = self.sub_bits(&shifted, &b1);
            q[i] = -lt;
            rem = self.mux_bits(lt, &shifted, &diff);
        }
        rem.truncate(n);
        // what every division obeys, which a search does not find in the circuit of a wide one: `r <= a`, and by a divisor
        // that is not zero `q <= a` and `r < b`
        let zero = self.eq_bits(b, &vec![FALSE; n]);
        let (above_r, above_q, below) = (self.ult(a, &rem), self.ult(a, &q), self.ult(&rem, b));
        self.sat.add_clause(&[-above_r]);
        self.sat.add_clause(&[zero, -above_q]);
        self.sat.add_clause(&[zero, below]);
        // by more than one, what is not zero gets smaller
        let mut one = vec![FALSE; n];
        one[0] = TRUE;
        let (more, is_zero, smaller) = (self.ult(&one, b), self.eq_bits(a, &vec![FALSE; n]), self.ult(&q, a));
        self.sat.add_clause(&[-more, is_zero, smaller]);
        self.quotients_are_ordered(a, b, &q);
        (q, rem)
    }

    fn shift(&mut self, a: &[i32], b: &[i32], left: bool, arith: bool) -> Vec<i32> {
        let n = a.len();
        let fill = if arith { a[n - 1] } else { FALSE };
        let mut m = 0;
        while (1usize << m) < n {
            m += 1;
        }
        let mut cur = a.to_vec();
        for k in 0..m.min(b.len()) {
            let by = 1usize << k;
            let moved: Vec<i32> = (0..n)
                .map(|i| {
                    if left {
                        if i >= by { cur[i - by] } else { FALSE }
                    } else if i + by < n {
                        cur[i + by]
                    } else {
                        fill
                    }
                })
                .collect();
            cur = self.mux_bits(b[k], &moved, &cur);
        }
        let high: Vec<i32> = b.iter().skip(m).copied().collect();
        let over = self.or_all(&high);
        let all_fill = vec![if left { FALSE } else { fill }; n];
        self.mux_bits(over, &all_fill, &cur)
    }

    fn bv_bin(&mut self, op: BvBin, a: &[i32], b: &[i32]) -> Vec<i32> {
        match op {
            BvBin::Add => self.add_bits(a, b, FALSE).0,
            BvBin::Mul => self.mul_bits(a, b),
            BvBin::And => a.iter().zip(b).map(|(&x, &y)| self.and2(x, y)).collect(),
            BvBin::Or => a.iter().zip(b).map(|(&x, &y)| self.or2(x, y)).collect(),
            BvBin::Xor => a.iter().zip(b).map(|(&x, &y)| self.xor2(x, y)).collect(),
            BvBin::Shl => self.shift(a, b, true, false),
            BvBin::Lshr => self.shift(a, b, false, false),
            BvBin::Ashr => self.shift(a, b, false, true),
            BvBin::Udiv => self.udivrem(a, b).0,
            BvBin::Urem => self.udivrem(a, b).1,
            BvBin::Concat => {
                let mut out = b.to_vec();
                out.extend_from_slice(a);
                out
            }
            BvBin::Sdiv | BvBin::Srem | BvBin::Smod => {
                let n = a.len();
                let (sa, sb) = (a[n - 1], b[n - 1]);
                let na = self.neg_bits(a);
                let nb = self.neg_bits(b);
                let abs_a = self.mux_bits(sa, &na, a);
                let abs_b = self.mux_bits(sb, &nb, b);
                let (q, r) = self.udivrem(&abs_a, &abs_b);
                match op {
                    BvBin::Sdiv => {
                        let neg = self.xor2(sa, sb);
                        let nq = self.neg_bits(&q);
                        self.mux_bits(neg, &nq, &q)
                    }
                    BvBin::Srem => {
                        let nr = self.neg_bits(&r);
                        self.mux_bits(sa, &nr, &r)
                    }
                    _ => {
                        // the sign follows the divisor
                        let zero = self.eq_bits(&r, &vec![FALSE; n]);
                        let nr = self.neg_bits(&r);
                        let r_plus_b = self.add_bits(&r, b, FALSE).0;
                        let nr_plus_b = self.add_bits(&nr, b, FALSE).0;
                        // s pos t pos: r; s neg t pos: -r + t; s pos t neg: r + t; both neg: -r
                        let when_a_neg = self.mux_bits(sb, &nr, &nr_plus_b);
                        let when_a_pos = self.mux_bits(sb, &r_plus_b, &r);
                        let signed = self.mux_bits(sa, &when_a_neg, &when_a_pos);
                        self.mux_bits(zero, &r, &signed)
                    }
                }
            }
        }
    }

    // ---- integers ----

    fn sext(v: &[i32], n: usize) -> Vec<i32> {
        let mut out = v.to_vec();
        let top = *v.last().unwrap_or(&FALSE);
        while out.len() < n {
            out.push(top);
        }
        out
    }

    fn z_const(c: i128) -> Vec<i32> {
        let mut n = 1;
        while n < 127 && !(-(1i128 << (n - 1)) <= c && c < (1i128 << (n - 1))) {
            n += 1;
        }
        (0..n).map(|i| if (c >> i) & 1 == 1 { TRUE } else { FALSE }).collect()
    }

    fn z_add(&mut self, a: &[i32], b: &[i32]) -> Vec<i32> {
        let n = a.len().max(b.len()) + 1;
        self.add_bits(&Self::sext(a, n), &Self::sext(b, n), FALSE).0
    }

    fn z_neg(&mut self, a: &[i32]) -> Vec<i32> {
        let a = Self::sext(a, a.len() + 1);
        self.neg_bits(&a)
    }

    fn z_mul(&mut self, a: &[i32], b: &[i32]) -> Vec<i32> {
        let n = a.len() + b.len();
        self.mul_bits(&Self::sext(a, n), &Self::sext(b, n))
    }

    fn z_cmp(&mut self, p: u8, a: &[i32], b: &[i32]) -> i32 {
        let n = a.len().max(b.len());
        let (a, b) = (Self::sext(a, n), Self::sext(b, n));
        match p {
            0 => self.slt(&a, &b),
            1 => -self.slt(&b, &a),
            2 => self.slt(&b, &a),
            _ => -self.slt(&a, &b),
        }
    }

    fn z_eq(&mut self, a: &[i32], b: &[i32]) -> i32 {
        let n = a.len().max(b.len());
        self.eq_bits(&Self::sext(a, n), &Self::sext(b, n))
    }

    // ---- values ----

    fn fresh_of(&mut self, sort: &Sort, bounds: Option<(Option<i128>, Option<i128>)>) -> Val {
        match sort {
            Sort::Bool => Val::B(self.var()),
            Sort::Bv(w) => Val::Bits((0..*w).map(|_| self.var()).collect()),
            Sort::Int => {
                if self.abstract_int {
                    return Val::Z(vec![FALSE]);
                }
                let n = match bounds {
                    Some((Some(lo), Some(hi))) => {
                        let mut n = 1u32;
                        while n < 127 && !(-(1i128 << (n - 1)) <= lo && hi < (1i128 << (n - 1))) {
                            n += 1;
                        }
                        n
                    }
                    _ => {
                        self.approx = true;
                        self.width
                    }
                };
                Val::Z((0..n).map(|_| self.var()).collect())
            }
            Sort::Array(i, e) => {
                let id = self.st_fresh();
                Val::A(std::rc::Rc::new(Arr::Base { id, index: (**i).clone(), elem: (**e).clone() }))
            }
        }
    }

    fn st_fresh(&mut self) -> u32 {
        // above every declared id
        self.generated += 1;
        self.st.next_var + self.generated
    }

    fn val_eq(&mut self, a: &Val, b: &Val) -> i32 {
        match (a, b) {
            (Val::B(x), Val::B(y)) => -self.xor2(*x, *y),
            (Val::Bits(x), Val::Bits(y)) => self.eq_bits(x, y),
            (Val::Z(x), Val::Z(y)) => {
                if self.abstract_int {
                    return self.var();
                }
                self.z_eq(x, y)
            }
            (Val::A(x), Val::A(y)) => {
                let (x, y) = (x.clone(), y.clone());
                let index = Self::arr_index(&x);
                let Some(points) = self.domain(&index, 256) else {
                    self.unsupported = true;
                    return FALSE;
                };
                let mut all = Vec::new();
                for p in points {
                    let l = self.select(&x, &p);
                    let r = self.select(&y, &p);
                    let e = self.val_eq(&l, &r);
                    all.push(e);
                }
                self.and_all(&all)
            }
            _ => {
                self.unsupported = true;
                FALSE
            }
        }
    }

    fn arr_index(a: &Arr) -> Sort {
        match a {
            Arr::Base { index, .. } => index.clone(),
            Arr::Store(a, ..) => Self::arr_index(a),
            Arr::Const(_, index) => index.clone(),
            Arr::Ite(_, a, _) => Self::arr_index(a),
        }
    }

    /// All the values of a finite sort, when there are at most `cap`.
    fn domain(&mut self, sort: &Sort, cap: usize) -> Option<Vec<Val>> {
        match sort {
            Sort::Bool => Some(vec![Val::B(FALSE), Val::B(TRUE)]),
            Sort::Bv(w) if *w <= 12 && (1usize << *w) <= cap => {
                Some((0..(1u128 << *w)).map(|v| Val::Bits(Self::bits_const(*w, v))).collect())
            }
            _ => None,
        }
    }

    fn select(&mut self, a: &std::rc::Rc<Arr>, index: &Val) -> Val {
        match &**a {
            Arr::Const(v, _) => (**v).clone(),
            Arr::Store(inner, i, v) => {
                let same = self.val_eq(i, index);
                let (i, v) = ((**i).clone(), (**v).clone());
                let _ = i;
                let below = self.select(inner, index);
                self.val_mux(same, &v, &below)
            }
            Arr::Ite(c, x, y) => {
                let l = self.select(x, index);
                let r = self.select(y, index);
                self.val_mux(*c, &l, &r)
            }
            Arr::Base { id, elem, .. } => {
                let key = (true, *id);
                if let Some(list) = self.apps.get(&key) {
                    for (args, res) in list {
                        if let (Some(Val::Bits(x)), Val::Bits(y)) = (args.first(), index)
                            && x == y
                        {
                            return res.clone();
                        }
                    }
                }
                let res = self.fresh_of(&elem.clone(), None);
                self.apps.entry(key).or_default().push((vec![index.clone()], res.clone()));
                res
            }
        }
    }

    fn val_mux(&mut self, c: i32, t: &Val, e: &Val) -> Val {
        match (t, e) {
            (Val::B(x), Val::B(y)) => Val::B(self.mux(c, *x, *y)),
            (Val::Bits(x), Val::Bits(y)) => Val::Bits(self.mux_bits(c, x, y)),
            (Val::Z(x), Val::Z(y)) => {
                let n = x.len().max(y.len());
                Val::Z(self.mux_bits(c, &Self::sext(x, n), &Self::sext(y, n)))
            }
            (Val::A(x), Val::A(y)) => Val::A(std::rc::Rc::new(Arr::Ite(c, x.clone(), y.clone()))),
            _ => {
                self.unsupported = true;
                Val::B(FALSE)
            }
        }
    }

    /// Equal arguments give equal values, for every function and every array that was read.
    fn ackermann(&mut self) {
        if self.ackermann_done {
            return;
        }
        self.ackermann_done = true;
        let keys: Vec<(bool, u32)> = self.apps.keys().copied().collect();
        for key in keys {
            let list = self.apps[&key].clone();
            for i in 0..list.len() {
                for j in i + 1..list.len() {
                    let mut same = Vec::new();
                    for (x, y) in list[i].0.iter().zip(&list[j].0) {
                        same.push(self.val_eq(x, y));
                    }
                    let args = self.and_all(&same);
                    let res = self.val_eq(&list[i].1, &list[j].1);
                    self.sat.add_clause(&[-args, res]);
                }
            }
        }
    }

    fn lookup_env(&self, id: u32) -> Option<Val> {
        self.env.iter().rev().find(|(i, _)| *i == id).map(|(_, v)| v.clone())
    }

    fn encode(&mut self, t: T) -> Val {
        if self.env.is_empty()
            && let Some(v) = self.memo.get(&t)
        {
            return v.clone();
        }
        let v = self.encode_node(t);
        if self.env.is_empty() {
            self.memo.insert(t, v.clone());
        }
        v
    }

    fn lit(&mut self, t: T) -> i32 {
        match self.encode(t) {
            Val::B(l) => l,
            _ => {
                self.unsupported = true;
                FALSE
            }
        }
    }

    fn bits(&mut self, t: T) -> Vec<i32> {
        match self.encode(t) {
            Val::Bits(b) => b,
            _ => {
                self.unsupported = true;
                vec![FALSE]
            }
        }
    }

    fn zbits(&mut self, t: T) -> Vec<i32> {
        match self.encode(t) {
            Val::Z(b) => b,
            _ => {
                self.unsupported = true;
                vec![FALSE]
            }
        }
    }

    fn encode_node(&mut self, t: T) -> Val {
        let node = self.st.node(t).clone();
        match node {
            Node::BoolC(b) => Val::B(if b { TRUE } else { FALSE }),
            Node::IntC(c) => Val::Z(Self::z_const(c)),
            Node::BvC(w, v) => Val::Bits(Self::bits_const(w, v)),
            Node::Unsupported => {
                self.unsupported = true;
                Val::B(FALSE)
            }
            Node::Var(id, sort) => {
                if let Some(v) = self.vars.get(&id) {
                    return v.clone();
                }
                let v = match &sort {
                    Sort::Array(i, e) => Val::A(std::rc::Rc::new(Arr::Base { id, index: (**i).clone(), elem: (**e).clone() })),
                    s => self.fresh_of(s, self.bounds.get(&id).copied()),
                };
                self.vars.insert(id, v.clone());
                v
            }
            Node::Bound(id, _) => match self.lookup_env(id) {
                Some(v) => v,
                None => {
                    self.unsupported = true;
                    Val::B(FALSE)
                }
            },
            Node::App(f, args) => {
                let (_, range) = self.st.funcs[f as usize].clone();
                let vals: Vec<Val> = args.iter().map(|&a| self.encode(a)).collect();
                // the same arguments again: the same value
                let key = (false, f);
                let res = self.fresh_of(&range, None);
                self.apps.entry(key).or_default().push((vals, res.clone()));
                res
            }
            Node::Not(a) => Val::B(-self.lit(a)),
            Node::And(items) => {
                let ls: Vec<i32> = items.iter().map(|&i| self.lit(i)).collect();
                Val::B(self.and_all(&ls))
            }
            Node::Or(items) => {
                let ls: Vec<i32> = items.iter().map(|&i| self.lit(i)).collect();
                Val::B(self.or_all(&ls))
            }
            Node::Xor(items) => {
                let mut acc = FALSE;
                for i in items {
                    let l = self.lit(i);
                    acc = self.xor2(acc, l);
                }
                Val::B(acc)
            }
            Node::Implies(a, b) => {
                let (x, y) = (self.lit(a), self.lit(b));
                Val::B(self.or2(-x, y))
            }
            Node::Eq(items) => {
                if let [a, b] = items.as_slice()
                    && let Some(equal) = self.equal_by_form(*a, *b)
                {
                    return Val::B(if equal { TRUE } else { FALSE });
                }
                let vals: Vec<Val> = items.iter().map(|&i| self.encode(i)).collect();
                let mut all = Vec::new();
                for w in vals.windows(2) {
                    all.push(self.val_eq(&w[0], &w[1]));
                }
                Val::B(self.and_all(&all))
            }
            Node::Distinct(items) => {
                if let [a, b] = items.as_slice()
                    && let Some(equal) = self.equal_by_form(*a, *b)
                {
                    return Val::B(if equal { FALSE } else { TRUE });
                }
                let vals: Vec<Val> = items.iter().map(|&i| self.encode(i)).collect();
                let mut all = Vec::new();
                for i in 0..vals.len() {
                    for j in i + 1..vals.len() {
                        let e = self.val_eq(&vals[i], &vals[j]);
                        all.push(-e);
                    }
                }
                Val::B(self.and_all(&all))
            }
            Node::Ite(c, a, b) => {
                let c = self.lit(c);
                let (x, y) = (self.encode(a), self.encode(b));
                self.val_mux(c, &x, &y)
            }
            Node::Bv(op, a, b) => {
                let (x, y) = (self.bits(a), self.bits(b));
                if op != BvBin::Concat && x.len() != y.len() {
                    self.unsupported = true;
                    return Val::Bits(x);
                }
                if op == BvBin::Mul
                    && let Some(bits) = self.quotient_times_divisor(a, b)
                {
                    return Val::Bits(bits);
                }
                let out = self.bv_bin(op, &x, &y);
                if op == BvBin::Udiv {
                    self.a_product_divided(a, &y, &out);
                }
                Val::Bits(out)
            }
            Node::BvNeg(a) => {
                let x = self.bits(a);
                Val::Bits(self.neg_bits(&x))
            }
            Node::BvNot(a) => Val::Bits(Self::not_bits(&self.bits(a))),
            Node::Extract(a, lo, w) => {
                let x = self.bits(a);
                if (lo + w) as usize > x.len() {
                    self.unsupported = true;
                    return Val::Bits(vec![FALSE]);
                }
                Val::Bits(x[lo as usize..(lo + w) as usize].to_vec())
            }
            Node::Repeat(a, n) => {
                let x = self.bits(a);
                let mut out = Vec::new();
                for _ in 0..n {
                    out.extend_from_slice(&x);
                }
                Val::Bits(out)
            }
            Node::BvCmp(p, a, b) => {
                let (x, y) = (self.bits(a), self.bits(b));
                if x.len() != y.len() {
                    self.unsupported = true;
                    return Val::B(FALSE);
                }
                let l = match p {
                    0 => self.slt(&x, &y),
                    1 => -self.slt(&y, &x),
                    2 => self.slt(&y, &x),
                    3 => -self.slt(&x, &y),
                    4 => self.ult(&x, &y),
                    5 => -self.ult(&y, &x),
                    6 => self.ult(&y, &x),
                    _ => -self.ult(&x, &y),
                };
                Val::B(l)
            }
            Node::IntCmp(p, a, b) => {
                let (x, y) = (self.zbits(a), self.zbits(b));
                if self.abstract_int {
                    return Val::B(self.var());
                }
                Val::B(self.z_cmp(p, &x, &y))
            }
            Node::Bv2Int(a, signed) => {
                let mut x = self.bits(a);
                if self.abstract_int {
                    return Val::Z(vec![FALSE]);
                }
                if !signed {
                    x.push(FALSE);
                }
                Val::Z(x)
            }
            Node::Int2Bv(a, w) => {
                let x = self.zbits(a);
                if self.abstract_int {
                    return Val::Bits((0..w).map(|_| self.var()).collect());
                }
                Val::Bits(Self::sext(&x, w as usize)[..w as usize].to_vec())
            }
            Node::IntAdd(items) => {
                let mut acc = vec![FALSE];
                for i in items {
                    let x = self.zbits(i);
                    acc = if self.abstract_int { vec![FALSE] } else { self.z_add(&acc, &x) };
                }
                Val::Z(acc)
            }
            Node::IntSub(a, b) => {
                let (x, y) = (self.zbits(a), self.zbits(b));
                if self.abstract_int {
                    return Val::Z(vec![FALSE]);
                }
                let ny = self.z_neg(&y);
                Val::Z(self.z_add(&x, &ny))
            }
            Node::IntMul(items) => {
                let mut acc = vec![TRUE, FALSE];
                for i in items {
                    let x = self.zbits(i);
                    acc = if self.abstract_int { vec![FALSE] } else { self.z_mul(&acc, &x) };
                }
                Val::Z(acc)
            }
            Node::IntAbs(a) => {
                let x = self.zbits(a);
                if self.abstract_int {
                    return Val::Z(vec![FALSE]);
                }
                let n = self.z_neg(&x);
                let x = Self::sext(&x, n.len());
                let sign = *x.last().unwrap_or(&FALSE);
                Val::Z(self.mux_bits(sign, &n, &x))
            }
            Node::IntDiv(a, b) | Node::IntMod(a, b) => {
                let is_div = matches!(self.st.node(t), Node::IntDiv(..));
                let c = match self.st.node(b) {
                    Node::IntC(c) if *c != 0 => *c,
                    _ => {
                        self.unsupported = true;
                        return Val::Z(vec![FALSE]);
                    }
                };
                let x = self.zbits(a);
                if self.abstract_int {
                    return Val::Z(vec![FALSE]);
                }
                // x = c*q + r with 0 <= r < |c|
                let qn = x.len() + 1;
                let q: Vec<i32> = (0..qn).map(|_| self.var()).collect();
                let abs = c.unsigned_abs() as i128;
                let rn = (128 - (abs as u128).leading_zeros()) as usize + 1;
                let r: Vec<i32> = (0..rn).map(|_| self.var()).collect();
                let cb = Self::z_const(c);
                let cq = self.z_mul(&cb, &q);
                let sum = self.z_add(&cq, &r);
                let e = self.z_eq(&sum, &x);
                self.sat.add_clause(&[e]);
                let zero = vec![FALSE];
                let nonneg = self.z_cmp(3, &r, &zero);
                self.sat.add_clause(&[nonneg]);
                let below = self.z_cmp(0, &r, &Self::z_const(abs));
                self.sat.add_clause(&[below]);
                Val::Z(if is_div { q } else { r })
            }
            Node::Select(a, i) => {
                let arr = match self.encode(a) {
                    Val::A(a) => a,
                    _ => {
                        self.unsupported = true;
                        return Val::B(FALSE);
                    }
                };
                let idx = self.encode(i);
                self.select(&arr, &idx)
            }
            Node::Store(a, i, v) => {
                let arr = match self.encode(a) {
                    Val::A(a) => a,
                    _ => {
                        self.unsupported = true;
                        return Val::B(FALSE);
                    }
                };
                let (idx, val) = (self.encode(i), self.encode(v));
                Val::A(std::rc::Rc::new(Arr::Store(arr, Box::new(idx), Box::new(val))))
            }
            Node::Broadcast(v, index) => {
                let val = self.encode(v);
                Val::A(std::rc::Rc::new(Arr::Const(Box::new(val), index)))
            }
            Node::Quant { forall, vars, body } => {
                let mut total = 1usize;
                let mut doms = Vec::new();
                for (_, s) in &vars {
                    match self.domain(s, 4096) {
                        Some(d) => {
                            total = total.saturating_mul(d.len());
                            doms.push(d);
                        }
                        None => {
                            self.unsupported = true;
                            return Val::B(FALSE);
                        }
                    }
                }
                if total > 4096 {
                    self.unsupported = true;
                    return Val::B(FALSE);
                }
                let mut results = Vec::new();
                for k in 0..total {
                    let mut rest = k;
                    let base = self.env.len();
                    for (n, (id, _)) in vars.iter().enumerate() {
                        let d = &doms[n];
                        self.env.push((*id, d[rest % d.len()].clone()));
                        rest /= d.len();
                    }
                    let l = self.lit(body);
                    self.env.truncate(base);
                    results.push(l);
                }
                Val::B(if forall { self.and_all(&results) } else { self.or_all(&results) })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bv(st: &mut Store, w: u32, v: u128) -> T {
        st.add(Node::BvC(w, v))
    }

    #[test]
    fn what_every_division_obeys_is_shown_on_wide_numbers() {
        let mut st = Store::new();
        let (a, b) = (st.var(Sort::Bv(64)), st.var(Sort::Bv(64)));
        let zero = st.add(Node::BvC(64, 0));
        let (q, r) = (st.add(Node::Bv(BvBin::Udiv, a, b)), st.add(Node::Bv(BvBin::Urem, a, b)));
        let nonzero = st.add(Node::Distinct(vec![b, zero]));
        // ule 5, ult 4
        for claim in [Node::BvCmp(5, q, a), Node::BvCmp(5, r, a), Node::BvCmp(4, r, b)] {
            let claim = st.add(claim);
            let not = st.add(Node::Not(claim));
            assert_eq!(st.check(&[nonzero, not]), Verdict::Unsat);
        }
    }

    /// The circuit and the facts told of it agree with the numbers, by zero too.
    #[test]
    fn division_is_the_division_of_the_numbers() {
        for a in 0..16u128 {
            for b in 0..16u128 {
                let (q, r) = if b == 0 { (15, a) } else { (a / b, a % b) };
                let mut st = Store::new();
                let (x, y) = (st.var(Sort::Bv(4)), st.var(Sort::Bv(4)));
                let (quotient, remainder) = (st.add(Node::Bv(BvBin::Udiv, x, y)), st.add(Node::Bv(BvBin::Urem, x, y)));
                // (only what the assertions use has a value)
                let (qv, rv) = (st.var(Sort::Bv(4)), st.var(Sort::Bv(4)));
                let (na, nb) = (st.add(Node::BvC(4, a)), st.add(Node::BvC(4, b)));
                let given: Vec<T> = [(x, na), (y, nb), (qv, quotient), (rv, remainder)].into_iter().map(|(l, r)| st.add(Node::Eq(vec![l, r]))).collect();
                let (verdict, values) = st.solve(&given, &[qv, rv]);
                assert_eq!((verdict, values), (Verdict::Sat, vec![Some(q), Some(r)]), "{a} / {b}");
            }
        }
    }

    #[test]
    fn a_long_chain_of_terms_is_encoded() {
        // on a thread's small stack, as the verifier's are
        std::thread::Builder::new()
            .stack_size(1 << 20)
            .spawn(|| {
                let mut st = Store::new();
                let x = st.var(Sort::Bv(4));
                let one = st.add(Node::BvC(4, 1));
                let mut sum = x;
                for _ in 0..20_000 {
                    sum = st.add(Node::Bv(BvBin::Add, sum, one));
                }
                // 20000 is 0 in four bits
                let ne = st.add(Node::Distinct(vec![sum, x]));
                assert_eq!(st.check(&[ne]), Verdict::Unsat);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn bit_vector_arithmetic_is_modular() {
        let mut st = Store::new();
        let x = st.var(Sort::Bv(4));
        let one = bv(&mut st, 4, 1);
        let fifteen = bv(&mut st, 4, 15);
        let sum = st.add(Node::Bv(BvBin::Add, x, one));
        let zero = bv(&mut st, 4, 0);
        // x = 15 and x + 1 = 0: sat; x + 1 = 0 and x = 3: unsat
        let a = st.add(Node::Eq(vec![x, fifteen]));
        let b = st.add(Node::Eq(vec![sum, zero]));
        assert_eq!(st.check(&[a, b]), Verdict::Sat);
        let three = bv(&mut st, 4, 3);
        let c = st.add(Node::Eq(vec![x, three]));
        assert_eq!(st.check(&[c, b]), Verdict::Unsat);
    }

    #[test]
    fn multiplication_and_division_agree() {
        let mut st = Store::new();
        let x = st.var(Sort::Bv(6));
        let seven = bv(&mut st, 6, 7);
        let prod = st.add(Node::Bv(BvBin::Mul, x, seven));
        let c49 = bv(&mut st, 6, 49);
        let eq = st.add(Node::Eq(vec![prod, c49]));
        assert_eq!(st.check(&[eq]), Verdict::Sat);
        // x / 7 = 7 and x % 7 = 0 means x = 49
        let q = st.add(Node::Bv(BvBin::Udiv, x, seven));
        let r = st.add(Node::Bv(BvBin::Urem, x, seven));
        let zero = bv(&mut st, 6, 0);
        let e1 = st.add(Node::Eq(vec![q, seven]));
        let e2 = st.add(Node::Eq(vec![r, zero]));
        let ne = st.add(Node::Eq(vec![x, c49]));
        let nne = st.add(Node::Not(ne));
        assert_eq!(st.check(&[e1, e2, nne]), Verdict::Unsat);
    }

    #[test]
    fn bounded_integers_are_decided_both_ways() {
        let mut st = Store::new();
        let x = st.var(Sort::Int);
        let zero = st.add(Node::IntC(0));
        let ten = st.add(Node::IntC(10));
        let c49 = st.add(Node::IntC(49));
        let ge = st.add(Node::IntCmp(3, x, zero));
        let lt = st.add(Node::IntCmp(0, x, ten));
        let sq = st.add(Node::IntMul(vec![x, x]));
        let eq = st.add(Node::Eq(vec![sq, c49]));
        // 0 <= x < 10, x*x = 49: x = 7
        assert_eq!(st.check(&[ge, lt, eq]), Verdict::Sat);
        let c50 = st.add(Node::IntC(50));
        let eq50 = st.add(Node::Eq(vec![sq, c50]));
        assert_eq!(st.check(&[ge, lt, eq50]), Verdict::Unsat);
    }

    #[test]
    fn unbounded_integers_are_sat_or_unknown_unless_the_bounds_clash() {
        let mut st = Store::new();
        let x = st.var(Sort::Int);
        let five = st.add(Node::IntC(5));
        let three = st.add(Node::IntC(3));
        let gt5 = st.add(Node::IntCmp(2, x, five));
        let lt3 = st.add(Node::IntCmp(0, x, three));
        assert_eq!(st.check(&[gt5]), Verdict::Sat);
        assert_eq!(st.check(&[gt5, lt3]), Verdict::Unsat);
        // x + 1 = x has no model in any width, but only the abstraction could say so: it cannot
        let one = st.add(Node::IntC(1));
        let sum = st.add(Node::IntAdd(vec![x, one]));
        let eq = st.add(Node::Eq(vec![sum, x]));
        assert_eq!(st.check(&[eq]), Verdict::Unknown);
    }

    #[test]
    fn uninterpreted_functions_are_congruent() {
        let mut st = Store::new();
        let f = st.declare_func(vec![Sort::Bv(3)], Sort::Bool);
        let x = st.var(Sort::Bv(3));
        let y = st.var(Sort::Bv(3));
        let fx = st.add(Node::App(f, vec![x]));
        let fy = st.add(Node::App(f, vec![y]));
        let xy = st.add(Node::Eq(vec![x, y]));
        let ne = st.add(Node::Xor(vec![fx, fy]));
        assert_eq!(st.check(&[xy, ne]), Verdict::Unsat);
        assert_eq!(st.check(&[ne]), Verdict::Sat);
    }

    #[test]
    fn quantifiers_over_small_domains_expand() {
        let mut st = Store::new();
        let id = st.fresh_id();
        let b = st.add(Node::Bound(id, Sort::Bv(3)));
        let zero = bv(&mut st, 3, 0);
        let ge = st.add(Node::BvCmp(7, b, zero));
        let all = st.add(Node::Quant { forall: true, vars: vec![(id, Sort::Bv(3))], body: ge });
        assert_eq!(st.check(&[all]), Verdict::Sat);
        let gt = st.add(Node::BvCmp(6, b, zero));
        let all_gt = st.add(Node::Quant { forall: true, vars: vec![(id, Sort::Bv(3))], body: gt });
        assert_eq!(st.check(&[all_gt]), Verdict::Unsat);
        let some_gt = st.add(Node::Quant { forall: false, vars: vec![(id, Sort::Bv(3))], body: gt });
        assert_eq!(st.check(&[some_gt]), Verdict::Sat);
    }

    #[test]
    fn arrays_read_what_was_stored() {
        let mut st = Store::new();
        let a = st.var(Sort::Array(Box::new(Sort::Bv(2)), Box::new(Sort::Bv(4))));
        let i = st.var(Sort::Bv(2));
        let v = bv(&mut st, 4, 9);
        let stored = st.add(Node::Store(a, i, v));
        let read = st.add(Node::Select(stored, i));
        let ne = st.add(Node::Eq(vec![read, v]));
        let bad = st.add(Node::Not(ne));
        assert_eq!(st.check(&[bad]), Verdict::Unsat);
        // storing the value that is there changes nothing
        let at = st.add(Node::Select(a, i));
        let same = st.add(Node::Store(a, i, at));
        let eq = st.add(Node::Eq(vec![same, a]));
        let neq = st.add(Node::Not(eq));
        assert_eq!(st.check(&[neq]), Verdict::Unsat);
    }

    #[test]
    fn signed_division_and_shifts() {
        let mut st = Store::new();
        let m7 = bv(&mut st, 4, 9); // -7
        let two = bv(&mut st, 4, 2);
        let q = st.add(Node::Bv(BvBin::Sdiv, m7, two));
        let m3 = bv(&mut st, 4, 13); // -3
        let e = st.add(Node::Eq(vec![q, m3]));
        assert_eq!(st.check(&[e]), Verdict::Sat);
        let r = st.add(Node::Bv(BvBin::Smod, m7, two));
        let one = bv(&mut st, 4, 1);
        let e2 = st.add(Node::Eq(vec![r, one]));
        assert_eq!(st.check(&[e2]), Verdict::Sat);
        let sh = st.add(Node::Bv(BvBin::Ashr, m7, one));
        let m4 = bv(&mut st, 4, 12);
        let e3 = st.add(Node::Eq(vec![sh, m4]));
        assert_eq!(st.check(&[e3]), Verdict::Sat);
    }
}
