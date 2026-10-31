//! `verify-ownership` against the reference interpreter in [`oracle`](super::oracle).
//!
//! Two properties are held, on programs a generator writes:
//!
//! * **Sound**: if an execution of a program does something the ownership rules forbid, the checker
//!   rejects the program (it looks at every path, so it may reject more, never less).
//! * **Precise enough**: a program that the generator wrote to be correct, and that the interpreter
//!   finds correct on every path it tries, is accepted.
//!
//! The first is the one that must never fail. The second is a measure: a program the checker rejects
//! and the interpreter accepts is either a path the interpreter did not take, or a place the checker is
//! more conservative than it needs to be; those are printed for a person to look at.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use super::{convert::run, oracle};
use crate::parser::{
    pass::{PassManager, PassRegistry, Pipeline},
    passes::register_standard,
};

/// The declarations every generated program starts with.
pub const PRELUDE: &str = "func.func private @peek(memref<?xi32> {borrow}) -> i32\n\
    func.func private @fill(memref<?xi32> {mut})\n\
    func.func private @take(memref<?xi32> {own})\n\
    func.func private @mk(index) -> memref<?xi32> attributes {res_attrs = [{own}]}\n\
    func.func private @peek2(memref<?xi32> {borrow}, memref<?xi32> {borrow}) -> i32\n\
    func.func private @mix(memref<?xi32> {mut}, memref<?xi32> {borrow})\n\
    func.func private @use(memref<?xi32> {mut, region = \"a\"}, struct<a: memref<?xi32>, b: memref<?xi32>> {borrow, holds = [\"a\"]})\n\
    func.func private @view_of(memref<?xi32> {mut, region = \"a\"}) -> memref<?xi32> attributes {res_attrs = [{mut, holds = [\"a\"]}]}\n\
    func.func private @two(memref<?xi32> {mut, region = \"a\"}, memref<?xi32> {mut, region = \"b\"}, struct<a: memref<?xi32>, b: memref<?xi32>> {borrow, holds = {a = [\"a\"], b = [\"b\"]}})\n\
    func.func private @use_slot(memref<?xi32> {mut, region = \"a\"}, memref<memref<?xi32>> {borrow, holds = [\"a\"]})\n\
    func.func @sink(%x: memref<?xi32> {own}) {\n memref.dealloc %x : memref<?xi32>\n func.return\n}\n\
    func.func @pass(%x: memref<?xi32> {own}) -> memref<?xi32> attributes {res_attrs = [{own}]} {\n func.return %x : memref<?xi32>\n}\n\
    func.func @fwd(%x: memref<?xi32> {mut, region = \"a\"}) -> memref<?xi32> attributes {res_attrs = [{mut, holds = [\"a\"]}]} {\n func.return %x : memref<?xi32>\n}\n\
    func.func @swap(%x: memref<?xi32> {own}, %y: memref<?xi32> {own}) -> (memref<?xi32>, memref<?xi32>) attributes {res_attrs = [{own}, {own}]} {\n func.return %y, %x : memref<?xi32>, memref<?xi32>\n}\n\
    func.func @both(%s: struct<a: memref<?xi32>, b: memref<?xi32>> {own}) {\n %p, %q = struct.unpack %s : struct<a: memref<?xi32>, b: memref<?xi32>>\n memref.dealloc %p : memref<?xi32>\n memref.dealloc %q : memref<?xi32>\n func.return\n}\n";

fn passes(c: &mut super::convert::Converted, pipeline: &str) -> bool {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(pipeline, &registry).expect("known passes");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok()
}

/// Whether `verify-ownership` rejects `src`; `None` if `src` is not a program the other checks accept
/// (a program that does not convert or type check says nothing about ownership).
pub fn static_rejects(src: &str) -> Option<bool> {
    let mut c = run(src);
    if c.has_error || !passes(&mut c, "verify-structure, verify-types") {
        return None;
    }
    Some(!passes(&mut c, "verify-ownership"))
}

/// What `verify-ownership` says about `src`.
pub fn explain(src: &str) -> String {
    let mut c = run(src);
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse("verify-ownership", &registry).expect("known passes");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    let _ = manager.run(&c.ctx, &mut c.module, &consumer, &codes);
    capture.take()
}

/// What the interpreter finds wrong in `main` of `src`.
pub fn dynamic(src: &str) -> Vec<oracle::Violation> {
    let c = run(src);
    assert!(!c.has_error, "{}\n{src}", c.diagnostics);
    oracle::explore(&c.module, &c.ctx, "main")
}

#[cfg(test)]
mod oracle_tests {
    use super::*;

    fn main_of(body: &str) -> String {
        format!("{PRELUDE}func.func @main(%n: index, %go: i1) {{\n{body}\n func.return\n}}")
    }

    fn kinds(body: &str) -> Vec<&'static str> {
        let mut k: Vec<&'static str> = dynamic(&main_of(body)).into_iter().map(|v| v.kind).collect();
        k.sort();
        k.dedup();
        k
    }

    const BUF: &str = "memref<?xi32>";

    #[test]
    fn a_correct_program_has_no_violation() {
        assert!(kinds(&format!(" %x = memref.alloc(%n) : {BUF}\n %r = func.call @peek(%x) : ({BUF}) -> i32\n memref.dealloc %x : {BUF}")).is_empty());
        assert!(kinds(&format!(" %x = memref.alloc(%n) : {BUF}\n func.call @take(%x) : ({BUF}) -> ()")).is_empty());
    }

    #[test]
    fn what_goes_wrong_is_what_the_rules_say() {
        assert_eq!(kinds(&format!(" %x = memref.alloc(%n) : {BUF}")), ["Leak"]);
        assert_eq!(kinds(&format!(" %x = memref.alloc(%n) : {BUF}\n memref.dealloc %x : {BUF}\n memref.dealloc %x : {BUF}")), ["UseAfterMove"]);
        assert_eq!(
            kinds(&format!(" %x = memref.alloc(%n) : {BUF}\n func.call @take(%x) : ({BUF}) -> ()\n %r = func.call @peek(%x) : ({BUF}) -> i32")),
            ["UseAfterMove"]
        );
        // a view freed
        let st = "struct<a: memref<?xi32>>";
        assert_eq!(
            kinds(&format!(" %x = memref.alloc(%n) : {BUF}\n %s = struct.make %x : {st}\n %v = struct.extract %s, a : {st}\n memref.dealloc %v : {BUF}")),
            ["FreeNonOwner", "Leak"].iter().copied().filter(|k| *k == "FreeNonOwner").collect::<Vec<_>>()
        );
        // written through a read only view
        assert!(kinds(&format!(
            " %x = memref.alloc(%n) : {BUF}\n %s = struct.make %x : {st}\n %v = struct.extract %s, a : {st}\n func.call @fill(%v) : ({BUF}) -> ()"
        ))
        .contains(&"WriteThroughBorrow"));
    }

    #[test]
    fn a_view_forbids_what_it_forbids_until_its_last_use() {
        let st = "struct<a: memref<?xi32>>";
        let lend = format!(" %x = memref.alloc(%n) : {BUF}\n %s = struct.make %x {{mut = [\"a\"]}} : {st}\n");
        let use_s = format!(" %v = struct.extract %s, a : {st}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n");
        let write_x = format!(" func.call @fill(%x) : ({BUF}) -> ()\n");
        let free = format!(" memref.dealloc %x : {BUF}");
        assert_eq!(kinds(&format!("{lend}{write_x}{use_s}{free}")), ["Conflict"]);
        assert!(kinds(&format!("{lend}{use_s}{write_x}{free}")).is_empty());
    }

    #[test]
    fn a_slot_owns_what_is_stored_in_it() {
        let slot = "memref<memref<?xi32>>";
        let put = format!(" %x = memref.alloc(%n) : {BUF}\n %c = memref.alloc() : {slot}\n memref.store %x, %c[] : {slot}\n");
        assert_eq!(kinds(&format!("{put} memref.dealloc %c : {slot}")), ["Leak"]);
        assert!(kinds(&format!("{put} %t = memref.load %c[] {{own}} : {slot}\n memref.dealloc %t : {BUF}\n memref.dealloc %c : {slot}")).is_empty());
        assert_eq!(kinds(&format!(" %c = memref.alloc() : {slot}\n %t = memref.load %c[] : {slot}\n memref.dealloc %c : {slot}")), ["EmptyLoad"]);
    }
}

// ---- the generator

const BUF: &str = "memref<?xi32>";
const ST: &str = "struct<a: memref<?xi32>, b: memref<?xi32>>";
const SLOT: &str = "memref<memref<?xi32>>";

/// A small deterministic generator of numbers (xorshift): the same seed makes the same program.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    fn percent(&mut self, p: u64) -> bool {
        self.next() % 100 < p
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    Owner,
    View,
    Moved,
}

#[derive(Clone)]
enum Var {
    Buf(String, State),
    Struct(String, [State; 2], bool),
    Slot(String, bool, bool),
}

/// Writes programs. It believes things about what it wrote (which variables own a buffer, which are
/// views, which are gone) and mostly acts on those beliefs, so most of what it writes is correct; with
/// `chaos` percent it ignores them. The interpreter, not the beliefs, says what a program does.
pub struct Gen {
    rng: Rng,
    chaos: u64,
    out: Vec<String>,
    vars: Vec<Var>,
    n: usize,
    /// Variables below this are outside the block being written: it only reads and lends them.
    floor: usize,
}

impl Gen {
    pub fn new(seed: u64, chaos: u64) -> Self {
        Gen { rng: Rng::new(seed), chaos, out: Vec::new(), vars: Vec::new(), n: 0, floor: 0 }
    }

    fn fresh(&mut self) -> String {
        self.n += 1;
        format!("%v{}", self.n)
    }

    fn emit(&mut self, line: String) {
        self.out.push(format!(" {line}"));
    }

    fn bufs(&self, states: &[State], from: usize) -> Vec<usize> {
        (from..self.vars.len()).filter(|&i| matches!(&self.vars[i], Var::Buf(_, s) if states.contains(s))).collect()
    }

    /// A buffer variable: one that is in a state the action wants, or (with the chaos) any.
    fn pick_buf(&mut self, states: &[State], from: usize) -> Option<usize> {
        let all = self.bufs(&[State::Owner, State::View, State::Moved], 0);
        if self.rng.percent(self.chaos) && !all.is_empty() {
            return Some(all[self.rng.below(all.len())]);
        }
        let ok = self.bufs(states, from);
        (!ok.is_empty()).then(|| ok[self.rng.below(ok.len())])
    }

    fn name(&self, i: usize) -> String {
        match &self.vars[i] {
            Var::Buf(n, _) | Var::Struct(n, _, _) | Var::Slot(n, _, _) => n.clone(),
        }
    }

    fn set(&mut self, i: usize, st: State) {
        if let Var::Buf(_, s) = &mut self.vars[i] {
            *s = st;
        }
    }

    fn alloc(&mut self) {
        let v = self.fresh();
        if self.rng.percent(30) {
            self.emit(format!("{v} = func.call @mk(%n) : (index) -> {BUF}"));
        } else {
            self.emit(format!("{v} = memref.alloc(%n) : {BUF}"));
        }
        self.vars.push(Var::Buf(v, State::Owner));
    }

    /// One action. `top` is whether it may give things away that were made outside the block.
    fn action(&mut self, depth: usize) {
        let floor = self.floor;
        match self.rng.below(23) {
            0 | 1 => self.alloc(),
            2 => {
                // free
                if let Some(i) = self.pick_buf(&[State::Owner], floor) {
                    let n = self.name(i);
                    self.emit(format!("memref.dealloc {n} : {BUF}"));
                    self.set(i, State::Moved);
                }
            }
            3 => {
                if let Some(i) = self.pick_buf(&[State::Owner, State::View], 0) {
                    let (n, r) = (self.name(i), self.fresh());
                    self.emit(format!("{r} = func.call @peek({n}) : ({BUF}) -> i32"));
                }
            }
            4 => {
                if let Some(i) = self.pick_buf(&[State::Owner], 0) {
                    let n = self.name(i);
                    self.emit(format!("func.call @fill({n}) : ({BUF}) -> ()"));
                }
            }
            5 => {
                if let Some(i) = self.pick_buf(&[State::Owner], floor) {
                    let n = self.name(i);
                    self.emit(format!("func.call @take({n}) : ({BUF}) -> ()"));
                    self.set(i, State::Moved);
                }
            }
            6 => {
                // two buffers into one call: the pair may be the same one
                let (a, b) = (self.pick_buf(&[State::Owner, State::View], 0), self.pick_buf(&[State::Owner, State::View], 0));
                if let (Some(a), Some(b)) = (a, b) {
                    let (x, y) = (self.name(a), self.name(b));
                    if self.rng.percent(50) {
                        let r = self.fresh();
                        self.emit(format!("{r} = func.call @peek2({x}, {y}) : ({BUF}, {BUF}) -> i32"));
                    } else if a != b || self.rng.percent(self.chaos) {
                        self.emit(format!("func.call @mix({x}, {y}) : ({BUF}, {BUF}) -> ()"));
                    }
                }
            }
            7 | 8 => self.make_struct(),
            9 => self.use_struct(),
            10 => self.slots(),
            11 => self.lend_and_use(),
            12 if depth < 2 => self.diamond(depth + 1),
            13 if depth < 2 => self.looped(depth + 1),
            14 => self.region_use(),
            15 => self.view_call(),
            16 => self.defined_call(),
            17 => self.region_two(),
            18 => self.region_slot(),
            _ => self.alloc(),
        }
    }

    /// A struct of views of a buffer, given with the buffer to a callee that says the struct is views of
    /// it. The struct is of that buffer, or (with the chaos) of another.
    fn region_use(&mut self) {
        let Some(x) = self.pick_buf(&[State::Owner], 0) else { return };
        let of = if self.rng.percent(self.chaos * 2) { self.pick_buf(&[State::Owner, State::View], 0).unwrap_or(x) } else { x };
        let (x, y, s) = (self.name(x), self.name(of), self.fresh());
        self.emit(format!("{s} = struct.make {y}, {y} {{borrow = [\"a\", \"b\"]}} : {ST}"));
        self.emit(format!("func.call @use({x}, {s}) : ({BUF}, {ST}) -> ()"));
        // the callee may have changed what the struct is views of: it is not used after, unless the chaos says
        if self.rng.percent(self.chaos * 2) {
            let (v, r) = (self.fresh(), self.fresh());
            self.emit(format!("{v} = struct.extract {s}, a : {ST}"));
            self.emit(format!("{r} = func.call @peek({v}) : ({BUF}) -> i32"));
        }
    }

    /// Two buffers and a struct of views, one in each field, given to a callee that names a region for each field.
    fn region_two(&mut self) {
        let (a, b) = (self.pick_buf(&[State::Owner], 0), self.pick_buf(&[State::Owner], 0));
        let (Some(a), Some(b)) = (a, b) else { return };
        if a == b && !self.rng.percent(self.chaos) {
            return;
        }
        let (x, y) = (self.name(a), self.name(b));
        // the struct is of the two in order, or (with the chaos) the other way round
        let (first, second) = if self.rng.percent(self.chaos * 2) { (y.clone(), x.clone()) } else { (x.clone(), y.clone()) };
        let s = self.fresh();
        self.emit(format!("{s} = struct.make {first}, {second} {{borrow = [\"a\", \"b\"]}} : {ST}"));
        self.emit(format!("func.call @two({x}, {y}, {s}) : ({BUF}, {BUF}, {ST}) -> ()"));
    }

    /// A view of a buffer stored in memory, which is given with the buffer to a callee that says what is in it is of the buffer.
    fn region_slot(&mut self) {
        let Some(a) = self.pick_buf(&[State::Owner], 0) else { return };
        let of = if self.rng.percent(self.chaos * 2) { self.pick_buf(&[State::Owner], 0).unwrap_or(a) } else { a };
        let (x, y) = (self.name(a), self.name(of));
        let (v, c) = (self.fresh(), self.fresh());
        self.emit(format!("{v} = func.call @view_of({y}) : ({BUF}) -> {BUF}"));
        self.emit(format!("{c} = memref.alloc() : {SLOT}"));
        self.emit(format!("memref.store {v}, {c}[] : {SLOT}"));
        self.emit(format!("func.call @use_slot({x}, {c}) : ({BUF}, {SLOT}) -> ()"));
        self.emit(format!("memref.dealloc {c} : {SLOT}"));
    }

    /// A call of a function that has a body: it takes a buffer, hands one back, or returns its own argument.
    fn defined_call(&mut self) {
        let floor = self.floor;
        match self.rng.below(5) {
            0 => {
                if let Some(i) = self.pick_buf(&[State::Owner], floor) {
                    let n = self.name(i);
                    self.emit(format!("func.call @sink({n}) : ({BUF}) -> ()"));
                    self.set(i, State::Moved);
                }
            }
            1 => {
                if let Some(i) = self.pick_buf(&[State::Owner], floor) {
                    let (n, v) = (self.name(i), self.fresh());
                    self.emit(format!("{v} = func.call @pass({n}) : ({BUF}) -> {BUF}"));
                    self.set(i, State::Moved);
                    self.vars.push(Var::Buf(v, State::Owner));
                }
            }
            2 => {
                if let Some(i) = self.pick_buf(&[State::Owner], 0) {
                    let (n, v) = (self.name(i), self.fresh());
                    self.emit(format!("{v} = func.call @fwd({n}) : ({BUF}) -> {BUF}"));
                    self.vars.push(Var::Buf(v, State::View));
                }
            }
            3 => {
                let (a, b) = (self.pick_buf(&[State::Owner], floor), self.pick_buf(&[State::Owner], floor));
                if let (Some(a), Some(b)) = (a, b) {
                    if a != b || self.rng.percent(self.chaos) {
                        let (x, y, p, q) = (self.name(a), self.name(b), self.fresh(), self.fresh());
                        self.emit(format!("{p}, {q} = func.call @swap({x}, {y}) : ({BUF}, {BUF}) -> ({BUF}, {BUF})"));
                        self.set(a, State::Moved);
                        self.set(b, State::Moved);
                        self.vars.push(Var::Buf(p, State::Owner));
                        self.vars.push(Var::Buf(q, State::Owner));
                    }
                }
            }
            _ => {
                let alive: Vec<usize> = (0..self.vars.len()).filter(|&i| matches!(&self.vars[i], Var::Struct(_, _, true))).collect();
                if let Some(&i) = alive.get(self.rng.below(alive.len().max(1))) {
                    if let Var::Struct(s, states, _) = self.vars[i].clone() {
                        if i >= floor && states == [State::Owner, State::Owner] {
                            self.emit(format!("func.call @both({s}) : ({ST}) -> ()"));
                            self.vars[i] = Var::Struct(s, states, false);
                        }
                    }
                }
            }
        }
    }

    /// A view a callee returns of a buffer, kept for later actions to use or to get in the way of.
    fn view_call(&mut self) {
        let Some(x) = self.pick_buf(&[State::Owner], 0) else { return };
        let (n, v) = (self.name(x), self.fresh());
        self.emit(format!("{v} = func.call @view_of({n}) : ({BUF}) -> {BUF}"));
        self.vars.push(Var::Buf(v, State::View));
    }

    fn make_struct(&mut self) {
        let (a, b) = (self.pick_buf(&[State::Owner], self.floor), self.pick_buf(&[State::Owner], self.floor));
        let (Some(a), Some(b)) = (a, b) else { return };
        if a == b && !self.rng.percent(self.chaos) {
            return;
        }
        let (x, y, s) = (self.name(a), self.name(b), self.fresh());
        // each field is moved in, or lent
        let mut attrs: Vec<String> = Vec::new();
        let mut states = [State::Moved, State::Moved];
        for (i, (idx, field)) in [(a, "a"), (b, "b")].into_iter().enumerate() {
            match self.rng.below(4) {
                0 => {
                    attrs.push(format!("borrow = [\"{field}\"]"));
                    states[i] = State::View;
                }
                1 => {
                    attrs.push(format!("mut = [\"{field}\"]"));
                    states[i] = State::View;
                }
                _ => {
                    states[i] = State::Owner;
                    self.set(idx, State::Moved);
                }
            }
        }
        // a field lent from a variable that is later used or moved is the point of the lending
        let dict = if attrs.is_empty() { String::new() } else { format!(" {{{}}}", attrs.join(", ")) };
        self.emit(format!("{s} = struct.make {x}, {y}{dict} : {ST}"));
        self.vars.push(Var::Struct(s, states, true));
    }

    fn use_struct(&mut self) {
        let alive: Vec<usize> = (0..self.vars.len()).filter(|&i| matches!(&self.vars[i], Var::Struct(_, _, true))).collect();
        if alive.is_empty() {
            return;
        }
        let i = alive[self.rng.below(alive.len())];
        let Var::Struct(s, states, _) = self.vars[i].clone() else { return };
        let field = self.rng.below(2);
        let f = ["a", "b"][field];
        match self.rng.below(4) {
            0 => {
                // read a field
                let (v, r) = (self.fresh(), self.fresh());
                self.emit(format!("{v} = struct.extract {s}, {f} : {ST}"));
                self.emit(format!("{r} = func.call @peek({v}) : ({BUF}) -> i32"));
            }
            1 if i >= self.floor || self.rng.percent(self.chaos) => {
                // take a field out
                let v = self.fresh();
                self.emit(format!("{v} = struct.extract {s}, {f} {{own}} : {ST}"));
                let mut st = states;
                let was = st[field];
                st[field] = State::Moved;
                self.vars[i] = Var::Struct(s, st, true);
                self.vars.push(Var::Buf(v, if was == State::Owner { State::Owner } else { State::View }));
            }
            2 if i >= self.floor || self.rng.percent(self.chaos) => {
                // take it apart
                let (x, y) = (self.fresh(), self.fresh());
                let borrow = self.rng.percent(30);
                let attr = if borrow { " {borrow}" } else { "" };
                self.emit(format!("{x}, {y} = struct.unpack {s}{attr} : {ST}"));
                if borrow {
                    self.vars.push(Var::Buf(x, State::View));
                    self.vars.push(Var::Buf(y, State::View));
                } else {
                    self.vars[i] = Var::Struct(s, states, false);
                    self.vars.push(Var::Buf(x, if states[0] == State::Owner { State::Owner } else { State::View }));
                    self.vars.push(Var::Buf(y, if states[1] == State::Owner { State::Owner } else { State::View }));
                }
            }
            _ => {
                let (v, r) = (self.fresh(), self.fresh());
                self.emit(format!("{v} = struct.extract {s}, {f} {{mut}} : {ST}"));
                self.emit(format!("{r} = func.call @peek({v}) : ({BUF}) -> i32"));
            }
        }
    }

    fn slots(&mut self) {
        let slot = (0..self.vars.len()).find(|&i| matches!(&self.vars[i], Var::Slot(_, _, true)));
        let Some(i) = slot else {
            let c = self.fresh();
            self.emit(format!("{c} = memref.alloc() : {SLOT}"));
            self.vars.push(Var::Slot(c, false, true));
            return;
        };
        let Var::Slot(c, full, _) = self.vars[i].clone() else { return };
        if full && i >= self.floor {
            let t = self.fresh();
            if self.rng.percent(50) {
                self.emit(format!("{t} = memref.load {c}[] {{own}} : {SLOT}"));
                self.vars[i] = Var::Slot(c, false, true);
                self.vars.push(Var::Buf(t, State::Owner));
            } else {
                let r = self.fresh();
                self.emit(format!("{t} = memref.load {c}[] : {SLOT}"));
                self.emit(format!("{r} = func.call @peek({t}) : ({BUF}) -> i32"));
            }
        } else if let Some(b) = self.pick_buf(&[State::Owner], self.floor) {
            let n = self.name(b);
            self.emit(format!("memref.store {n}, {c}[] : {SLOT}"));
            self.set(b, State::Moved);
            self.vars[i] = Var::Slot(c, true, true);
        }
    }

    /// A view that is made, kept while something else is done, and used after.
    fn lend_and_use(&mut self) {
        let Some(b) = self.pick_buf(&[State::Owner], self.floor) else { return };
        let (x, s, v, r) = (self.name(b), self.fresh(), self.fresh(), self.fresh());
        let mutt = self.rng.percent(40);
        let how = if mutt { "mut" } else { "borrow" };
        // a struct of one buffer would do, but the type has two fields: the second is a fresh one
        let other = self.fresh();
        self.emit(format!("{other} = memref.alloc(%n) : {BUF}"));
        self.emit(format!("{s} = struct.make {x}, {other} {{{how} = [\"a\"]}} : {ST}"));
        self.emit(format!("{v} = struct.extract {s}, a : {ST}"));
        // something happens to the buffer while the view is held
        match self.rng.below(4) {
            3 => self.emit(format!("func.call @mix({x}, {v}) : ({BUF}, {BUF}) -> ()")),
            0 => self.emit(format!("func.call @fill({x}) : ({BUF}) -> ()")),
            1 => {
                let q = self.fresh();
                self.emit(format!("{q} = func.call @peek({x}) : ({BUF}) -> i32"));
            }
            _ => {}
        }
        self.emit(format!("{r} = func.call @peek({v}) : ({BUF}) -> i32"));
        // the struct still owns the second buffer
        self.vars.push(Var::Struct(s, [State::View, State::Owner], true));
    }

    /// A block's own variables are dropped at its end, so it leaves things as it found them.
    fn arm(&mut self, depth: usize) {
        let (saved_floor, start) = (self.floor, self.vars.len());
        let saved: Vec<Var> = self.vars.clone();
        self.floor = start;
        for _ in 0..1 + self.rng.below(4) {
            self.action(depth);
        }
        self.drop_from(start);
        self.vars = saved;
        self.floor = saved_floor;
    }

    fn diamond(&mut self, depth: usize) {
        self.n += 1;
        let id = self.n;
        // a block inside another tests another condition, so that every path of the nest can be taken
        self.emit(format!("cf.cond_br %g{}, ^t{id}, ^e{id}", (depth - 1) % 3));
        self.out.push(format!("^t{id}:"));
        self.arm(depth);
        self.emit(format!("cf.br ^j{id}"));
        self.out.push(format!("^e{id}:"));
        self.arm(depth);
        self.emit(format!("cf.br ^j{id}"));
        self.out.push(format!("^j{id}:"));
    }

    fn looped(&mut self, depth: usize) {
        self.n += 1;
        let id = self.n;
        self.emit(format!("scf.for %i{id} = %c0 to %n step %c1 {{"));
        self.arm(depth);
        self.emit("}".to_owned());
    }

    /// Frees what the variables from `from` on still own.
    fn drop_from(&mut self, from: usize) {
        for i in from..self.vars.len() {
            match self.vars[i].clone() {
                Var::Buf(n, State::Owner) => {
                    self.emit(format!("memref.dealloc {n} : {BUF}"));
                    self.vars[i] = Var::Buf(n, State::Moved);
                }
                Var::Struct(s, states, true) => {
                    let (x, y) = (self.fresh(), self.fresh());
                    self.emit(format!("{x}, {y} = struct.unpack {s} : {ST}"));
                    for (name, st) in [(x, states[0]), (y, states[1])] {
                        if st == State::Owner {
                            self.emit(format!("memref.dealloc {name} : {BUF}"));
                        }
                    }
                    self.vars[i] = Var::Struct(s, states, false);
                }
                Var::Slot(c, full, true) => {
                    if full {
                        let t = self.fresh();
                        self.emit(format!("{t} = memref.load {c}[] {{own}} : {SLOT}"));
                        self.emit(format!("memref.dealloc {t} : {BUF}"));
                    }
                    self.emit(format!("memref.dealloc {c} : {SLOT}"));
                    self.vars[i] = Var::Slot(c, false, false);
                }
                _ => {}
            }
        }
    }

    /// A whole program: the declarations, and a `main` of that many actions, then everything dropped.
    pub fn program(&mut self, actions: usize) -> Vec<String> {
        self.out.clear();
        self.vars.clear();
        self.n = 0;
        self.floor = 0;
        self.emit("%c0 = arith.constant 0 : index".to_owned());
        self.emit("%c1 = arith.constant 1 : index".to_owned());
        for _ in 0..actions {
            self.action(0);
        }
        self.drop_from(0);
        self.out.clone()
    }
}

/// The statements a mutation may change: not labels, branches, loop headers or the closing brace.
fn simple(line: &str) -> bool {
    let t = line.trim();
    !(t.is_empty() || t.starts_with('^') || t.starts_with("cf.") || t.starts_with("scf.") || t.starts_with('}') || t.starts_with("func.return") || t.contains("arith.constant"))
}

/// A program with a statement removed, repeated or swapped with the next.
pub fn mutate(lines: &[String], rng: &mut Rng) -> Vec<String> {
    let mut lines = lines.to_vec();
    let at: Vec<usize> = (0..lines.len()).filter(|&i| simple(&lines[i])).collect();
    if at.is_empty() {
        return lines;
    }
    let i = at[rng.below(at.len())];
    match rng.below(3) {
        0 => {
            lines.remove(i);
        }
        1 => {
            let copy = lines[i].clone();
            lines.insert(i, copy);
        }
        _ => {
            if i + 1 < lines.len() && simple(&lines[i + 1]) {
                lines.swap(i, i + 1);
            }
        }
    }
    lines
}

pub fn source(lines: &[String]) -> String {
    format!("{PRELUDE}func.func @main(%n: index, %g0: i1, %g1: i1, %g2: i1) {{\n{}\n func.return\n}}", lines.join("\n"))
}

#[derive(Default, Debug)]
pub struct Tally {
    pub programs: usize,
    pub converted: usize,
    pub wrong: usize,
    pub clean: usize,
    pub unsound: Vec<String>,
    pub imprecise: Vec<String>,
}

/// Writes `count` programs from `seed`, mutating some, and holds the checker to the interpreter.
pub fn fuzz(seed: u64, count: usize, chaos: u64, mutate_percent: u64) -> Tally {
    let mut tally = Tally::default();
    let mut rng = Rng::new(seed ^ 0xABCD);
    for k in 0..count {
        let mut writer = Gen::new(seed.wrapping_add(k as u64), chaos);
        let size = 3 + rng.below(10);
        let mut lines = writer.program(size);
        if rng.percent(mutate_percent) {
            lines = mutate(&lines, &mut rng);
        }
        let src = source(&lines);
        tally.programs += 1;
        let Some(rejected) = static_rejects(&src) else { continue };
        tally.converted += 1;
        let found = dynamic(&src);
        if found.is_empty() {
            tally.clean += 1;
            if rejected {
                tally.imprecise.push(src);
            }
        } else {
            tally.wrong += 1;
            if !rejected {
                tally.unsound.push(format!("{src}\n// the interpreter found: {found:?}"));
            }
        }
    }
    tally
}

#[cfg(test)]
mod fuzz_tests {
    use super::*;

    fn report(name: &str, t: &Tally) {
        eprintln!(
            "{name}: {} programs, {} valid, {} wrong on some path, {} clean; unsound {}, rejected though clean {}",
            t.programs, t.converted, t.wrong, t.clean, t.unsound.len(), t.imprecise.len()
        );
    }

    #[test]
    fn the_checker_rejects_every_program_the_interpreter_finds_wrong() {
        let mut all = Tally::default();
        for seed in 0..3u64 {
            let t = fuzz(seed * 1_000_003, 300, 6, 60);
            report(&format!("seed {seed}"), &t);
            all.programs += t.programs;
            all.converted += t.converted;
            all.wrong += t.wrong;
            all.clean += t.clean;
            all.unsound.extend(t.unsound);
            all.imprecise.extend(t.imprecise);
        }
        report("all", &all);
        for (i, p) in all.unsound.iter().take(3).enumerate() {
            eprintln!("---- unsound {i}\n{p}");
        }
        let show = std::env::var("SHOW_IMPRECISE").is_ok();
        for (i, p) in all.imprecise.iter().take(if show { 100 } else { 0 }).enumerate() {
            eprintln!("---- rejected though clean {i}\n{}\n{}", p.split_once("func.func @main").map_or(p.as_str(), |x| x.1), explain(p));
        }
        assert!(all.unsound.is_empty(), "{} programs went wrong and were accepted", all.unsound.len());
        assert!(all.converted > 200, "the generator writes programs that convert");
    }

    /// `FUZZ_COUNT=30000 FUZZ_SEED=7 cargo test -p dark-lang-dil --lib fuzz_long -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn fuzz_long() {
        let count: usize = std::env::var("FUZZ_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(10_000);
        let seed: u64 = std::env::var("FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let mut all = Tally::default();
        // quiet and careful, rough and mutated, and everything in between
        for (k, (chaos, mutated)) in [(0, 0), (0, 100), (3, 40), (8, 70), (20, 30), (40, 100)].into_iter().enumerate() {
            let t = fuzz(seed.wrapping_mul(7919).wrapping_add(k as u64 * 104_729), count / 6, chaos, mutated);
            report(&format!("chaos {chaos}% mutated {mutated}%"), &t);
            all.programs += t.programs;
            all.converted += t.converted;
            all.wrong += t.wrong;
            all.clean += t.clean;
            all.unsound.extend(t.unsound);
            all.imprecise.extend(t.imprecise);
        }
        report("all", &all);
        for (i, p) in all.unsound.iter().take(5).enumerate() {
            eprintln!("---- unsound {i}\n{p}");
        }
        for (i, p) in all.imprecise.iter().take(5).enumerate() {
            eprintln!("---- rejected though clean {i}\n{}\n{}", p.split_once("func.func @main").map_or(p.as_str(), |x| x.1), explain(p));
        }
        assert!(all.unsound.is_empty(), "{} programs went wrong and were accepted", all.unsound.len());
    }
}
