//! Random programs of the lowered dialects, for the fuzzers of the passes that delete checks. A check is a `cf.assert` or a
//! contract op whose message is `checkN:`, or a store into an array marked `// checkN:`.
//!
//! The programs have integers of three widths, branches with joins, switches, early returns, loops of blocks, `scf` and
//! `affine`, `scf` regions, calls of a helper, locals in memory (also written by a call), raw pointers, arrays and their
//! lengths, elements and fields read twice, structs, overflow intrinsics, and checks that sit close to what the branches and
//! ranges around them say.

use std::fmt::Write as _;

use crate::vm::Value;

pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(crate) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub(crate) fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    fn pick<'a, T>(&mut self, of: &'a [T]) -> &'a T {
        &of[self.below(of.len() as u64) as usize]
    }
}

const WIDTHS: [u32; 3] = [8, 32, 64];
const PREDICATES: [&str; 10] = ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"];
const SMALL: [i64; 14] = [0, 1, 2, 3, 4, 7, 8, 10, 100, 127, -1, -2, -100, -128];

/// A comparison a branch or a check was made of: what a later one is a variation of.
#[derive(Clone)]
struct Compared {
    width: u32,
    left: String,
    right: String,
}

#[derive(Default)]
struct Function {
    /// Only what `verify-contracts` follows is written, with a `pre`, `post`s and loop invariants.
    contracts: bool,
    /// The number of the last check written, over all functions of the program.
    checks: u32,
    /// The helper's `post`, of its parameters and what it returns: it is said at each return and again for its callers.
    promise: Option<Promise>,
    text: String,
    /// The values that may be used here, with their widths.
    values: Vec<(String, u32)>,
    compared: Vec<Compared>,
    /// Locals in memory, with their widths: each written before anything reads it.
    slots: Vec<(String, u32)>,
    /// Raw pointers to an `i32`, each written before anything reads it.
    pointers: Vec<String>,
    /// Arrays of `i32` with a length known only when run.
    arrays: Vec<String>,
    /// Four `i32`s behind a raw pointer and four in a memref, all written before anything reads them.
    blocks: Vec<String>,
    tables: Vec<String>,
    /// Inside the region of an `scf` loop, which is one block: nothing that branches may be written.
    straight: bool,
    /// Inside an `scf.execute_region` giving a value of this width: a way out yields, it does not return.
    yields: Option<u32>,
    next: u32,
}

impl Function {
    fn name(&mut self, prefix: &str) -> String {
        self.next += 1;
        format!("%{prefix}{}", self.next)
    }

    fn line(&mut self, line: &str) {
        let _ = writeln!(self.text, "  {line}");
    }

    fn label(&mut self, label: &str) {
        let _ = writeln!(self.text, "{label}:");
    }

    fn constant(&mut self, rng: &mut Rng, width: u32) -> String {
        let value = if rng.one_in(6) {
            // the ends of the width
            let min = i64::MIN >> (64 - width);
            let max = i64::MAX >> (64 - width);
            *rng.pick(&[min, max, min + 1, max - 1])
        } else {
            *rng.pick(&SMALL)
        };
        self.number(value, width)
    }

    fn number(&mut self, value: i64, width: u32) -> String {
        let name = self.name("k");
        self.line(&format!("{name} = arith.constant {value} : i{width}"));
        name
    }

    fn value(&mut self, rng: &mut Rng, width: u32) -> String {
        let of: Vec<&String> = self.values.iter().filter(|(_, w)| *w == width).map(|(n, _)| n).collect();
        if of.is_empty() || rng.one_in(5) {
            return self.constant(rng, width);
        }
        // the latest ones more often
        let at = if rng.one_in(2) { of.len() - 1 - rng.below(of.len().min(3) as u64) as usize } else { rng.below(of.len() as u64) as usize };
        of[at].clone()
    }

    fn binary(&mut self, op: &str, left: &str, right: &str, width: u32) -> String {
        let name = self.name("v");
        self.line(&format!("{name} = arith.{op} {left}, {right} : i{width}"));
        name
    }

    fn compute(&mut self, rng: &mut Rng) {
        let width = *rng.pick(&WIDTHS);
        let left = self.value(rng, width);
        let result = match rng.below(9) {
            0..=2 => {
                let op = *rng.pick(&["addi", "subi", "muli"]);
                let right = if self.contracts && op == "muli" && width > 8 { self.constant(rng, width) } else { self.value(rng, width) };
                self.binary(op, &left, &right, width)
            }
            3 => {
                let op = *rng.pick(&["andi", "ori", "xori"]);
                let right = self.value(rng, width);
                self.binary(op, &left, &right, width)
            }
            4 => {
                let op = *rng.pick(&["shli", "shrsi", "shrui"]);
                let by = self.number(rng.below(u64::from(width)) as i64, width);
                self.binary(op, &left, &by, width)
            }
            5 => {
                // never by zero, and unsigned, so never `MIN / -1`
                let op = *rng.pick(&["divui", "remui"]);
                let by = self.number(*rng.pick(&[1, 2, 3, 4, 7, 8, 10, 100]), width);
                self.binary(op, &left, &by, width)
            }
            6 => {
                let other = self.value(rng, width);
                let condition = self.condition(rng, 1);
                let name = self.name("v");
                self.line(&format!("{name} = arith.select {condition}, {left}, {other} : i{width}"));
                name
            }
            _ => {
                let to = *rng.pick(&WIDTHS);
                if to == width {
                    left
                } else {
                    let op = if to < width { "trunci" } else { *rng.pick(&["extsi", "extui"]) };
                    let name = self.name("v");
                    self.line(&format!("{name} = arith.{op} {left} : i{width} to i{to}"));
                    self.values.push((name, to));
                    return;
                }
            }
        };
        self.values.push((result, width));
    }

    fn compare(&mut self, predicate: &str, of: &Compared) -> String {
        let name = self.name("c");
        self.line(&format!("{name} = arith.cmpi {predicate}, {}, {} : i{}", of.left, of.right, of.width));
        name
    }

    /// An `i1`.
    fn condition(&mut self, rng: &mut Rng, depth: u32) -> String {
        if depth < 3 && rng.one_in(6) {
            let left = self.condition(rng, depth + 1);
            let right = self.condition(rng, depth + 1);
            let op = *rng.pick(&["andi", "ori", "xori"]);
            return self.binary(op, &left, &right, 1);
        }
        let predicate = *rng.pick(&PREDICATES);
        // most often a variation of an earlier one: the same sides, or one a step away
        let of = if !self.compared.is_empty() && !rng.one_in(3) {
            let mut of = rng.pick(&self.compared).clone();
            match rng.below(6) {
                0 => {
                    let step = self.number(*rng.pick(&[1, -1, 2]), of.width);
                    let op = *rng.pick(&["addi", "subi"]);
                    of.right = self.binary(op, &of.right.clone(), &step, of.width);
                }
                1 => {
                    let step = self.number(*rng.pick(&[1, -1, 2]), of.width);
                    let op = *rng.pick(&["addi", "subi"]);
                    of.left = self.binary(op, &of.left.clone(), &step, of.width);
                }
                2 => std::mem::swap(&mut of.left, &mut of.right),
                3 => of.right = self.value(rng, of.width),
                _ => {}
            }
            of
        } else {
            let width = *rng.pick(&WIDTHS);
            let left = self.value(rng, width);
            let right = if rng.one_in(2) { self.constant(rng, width) } else { self.value(rng, width) };
            Compared { width, left, right }
        };
        let name = self.compare(predicate, &of);
        self.compared.push(of);
        name
    }

    /// A check of a bound that a mask or a remainder gives, at it or just inside it.
    fn bounded(&mut self, rng: &mut Rng) {
        let width = *rng.pick(&WIDTHS);
        let value = self.value(rng, width);
        let bound = *rng.pick(&[1_i64, 3, 7, 8, 10, 100]);
        let by = self.number(bound, width);
        let op = *rng.pick(&["andi", "remui"]);
        let of = if op == "remui" && bound == 0 { value.clone() } else { self.binary(op, &value, &by, width) };
        let limit = bound + *rng.pick(&[-1, 0, 0, 1]);
        let limit = self.number(limit, width);
        let compared = Compared { width, left: of.clone(), right: limit };
        let condition = self.compare(rng.pick(&["ult", "ule", "slt", "sle", "sge"]), &compared);
        self.check(&condition);
        self.values.push((of, width));
        self.compared.push(compared);
    }

    fn number_check(&mut self) -> u32 {
        self.checks += 1;
        self.checks
    }

    fn check(&mut self, condition: &str) {
        let n = self.number_check();
        self.line(&format!("cf.assert {condition}, \"check{n}:\""));
    }

    /// What `inner` adds may be used only inside it.
    fn scoped(&mut self, inner: impl FnOnce(&mut Self)) {
        let (values, compared) = (self.values.len(), self.compared.len());
        inner(self);
        self.values.truncate(values);
        self.compared.truncate(compared);
    }

    fn slots(&mut self, rng: &mut Rng) {
        for _ in 0..rng.below(3) {
            let width = *rng.pick(&WIDTHS);
            let slot = self.name("s");
            self.line(&format!("{slot} = memref.alloca() : memref<i{width}>"));
            let first = self.value(rng, width);
            self.line(&format!("memref.store {first}, {slot}[] : memref<i{width}>"));
            self.slots.push((slot, width));
        }
        for _ in 0..rng.below(3) {
            let (one, pointer) = (self.number(1, 64), self.name("q"));
            self.line(&format!("{pointer} = llvm.alloca {one} x i32 : (i64) -> !llvm.ptr"));
            let first = self.value(rng, 32);
            self.line(&format!("llvm.store {first}, {pointer} : i32, !llvm.ptr"));
            self.pointers.push(pointer);
        }
        for _ in 0..if self.contracts { 0 } else { rng.below(2) } {
            let (four, block, table) = (self.number(4, 64), self.name("q"), self.name("t"));
            self.line(&format!("{block} = llvm.alloca {four} x i32 : (i64) -> !llvm.ptr"));
            self.line(&format!("{table} = memref.alloca() : memref<4xi32>"));
            for at in 0..4 {
                let (first, to) = (self.value(rng, 32), self.number(at, 32));
                let element = self.element_of(&block, &to);
                self.line(&format!("llvm.store {first}, {element} : i32, !llvm.ptr"));
                let index = self.index_of(&to);
                self.line(&format!("memref.store {first}, {table}[{index}] : memref<4xi32>"));
            }
            self.blocks.push(block);
            self.tables.push(table);
        }
        for _ in 0..if self.contracts { 0 } else { rng.below(3) } {
            // between 1 and 8 long
            let any = self.value(rng, 32);
            let (mask, one) = (self.number(7, 32), self.number(1, 32));
            let below = self.binary("andi", &any, &mask, 32);
            let length = self.binary("addi", &below, &one, 32);
            let (at, array) = (self.name("x"), self.name("r"));
            self.line(&format!("{at} = arith.index_cast {length} : i32 to index"));
            self.line(&format!("{array} = memref.alloca({at}) : memref<?xi32>"));
            self.arrays.push(array);
        }
    }

    fn load_pointer(&mut self, pointer: &str) -> String {
        let name = self.name("m");
        self.line(&format!("{name} = llvm.load {pointer} : !llvm.ptr -> i32"));
        name
    }

    fn store_pointer(&mut self, rng: &mut Rng, pointer: &str) {
        let value = self.value(rng, 32);
        self.line(&format!("llvm.store {value}, {pointer} : i32, !llvm.ptr"));
    }

    /// A load or a store through a raw pointer.
    fn raw(&mut self, rng: &mut Rng) {
        if self.pointers.is_empty() {
            return self.compute(rng);
        }
        let pointer = rng.pick(&self.pointers).clone();
        if rng.one_in(3) {
            self.store_pointer(rng, &pointer);
        } else {
            let value = self.load_pointer(&pointer);
            self.values.push((value, 32));
        }
    }

    /// A check against what is in memory, and the same check against a second load, maybe with a write between.
    fn reload(&mut self, rng: &mut Rng, calls: bool) {
        let slots: Vec<String> = self.slots.iter().filter(|(_, w)| *w == 32).map(|(n, _)| n.clone()).collect();
        let raw = !self.pointers.is_empty() && (slots.is_empty() || rng.one_in(2));
        if !raw && slots.is_empty() {
            return self.compute(rng);
        }
        let from = rng.pick(if raw { &self.pointers } else { &slots }).clone();
        let left = self.value(rng, 32);
        // often what was just written there: the check then holds until something else writes
        let predicate = if rng.one_in(2) {
            if raw {
                self.line(&format!("llvm.store {left}, {from} : i32, !llvm.ptr"));
            } else {
                self.line(&format!("memref.store {left}, {from}[] : memref<i32>"));
            }
            *rng.pick(&["eq", "sle", "uge"])
        } else {
            *rng.pick(&PREDICATES)
        };
        for turn in 0..2 {
            let held = if raw {
                self.load_pointer(&from)
            } else {
                let name = self.name("m");
                self.line(&format!("{name} = memref.load {from}[] : memref<i32>"));
                name
            };
            let compared = Compared { width: 32, left: left.clone(), right: held };
            let condition = self.compare(predicate, &compared);
            self.check(&condition);
            self.compared.push(compared);
            if turn == 0 && rng.one_in(2) {
                if raw {
                    // through this pointer or another
                    let to = rng.pick(&self.pointers).clone();
                    self.store_pointer(rng, &to);
                } else {
                    self.memory(rng, calls);
                }
            }
        }
    }

    fn element_of(&mut self, block: &str, at: &str) -> String {
        let name = self.name("g");
        self.line(&format!("{name} = llvm.getelementptr {block}[{at}] : (!llvm.ptr, i32) -> !llvm.ptr, i32"));
        name
    }

    fn index_of(&mut self, at: &str) -> String {
        let name = self.name("x");
        self.line(&format!("{name} = arith.index_castui {at} : i32 to index"));
        name
    }

    /// One of four places.
    fn place(&mut self, rng: &mut Rng) -> String {
        let (any, three) = (self.value(rng, 32), self.number(3, 32));
        self.binary("andi", &any, &three, 32)
    }

    /// A check of an element of a block or a table, and the same check of an element read again, its address written again:
    /// the same place or another, maybe with a store between.
    fn again(&mut self, rng: &mut Rng) {
        if self.blocks.is_empty() {
            return self.field_again(rng);
        }
        let raw = rng.one_in(2);
        let from = rng.pick(if raw { &self.blocks } else { &self.tables }).clone();
        let at = self.place(rng);
        let left = self.value(rng, 32);
        let predicate = *rng.pick(&PREDICATES);
        for turn in 0..2 {
            let here = if turn == 1 && rng.one_in(4) { self.place(rng) } else { at.clone() };
            let held = if raw {
                let element = self.element_of(&from, &here);
                self.load_pointer(&element)
            } else {
                let (index, name) = (self.index_of(&here), self.name("m"));
                self.line(&format!("{name} = memref.load {from}[{index}] : memref<4xi32>"));
                name
            };
            let compared = Compared { width: 32, left: left.clone(), right: held };
            let condition = self.compare(predicate, &compared);
            self.check(&condition);
            self.compared.push(compared);
            if turn == 0 && rng.one_in(2) {
                let (value, to) = (self.value(rng, 32), self.place(rng));
                if raw {
                    let element = self.element_of(&from, &to);
                    self.line(&format!("llvm.store {value}, {element} : i32, !llvm.ptr"));
                } else {
                    let index = self.index_of(&to);
                    self.line(&format!("memref.store {value}, {from}[{index}] : memref<4xi32>"));
                }
            }
        }
    }

    /// A check of a field of a struct that is one of two, and the same check of a field read again.
    fn field_again(&mut self, rng: &mut Rng) {
        let ty = "struct<x: i32, y: i32>";
        let mut made = Vec::new();
        for _ in 0..2 {
            let (a, b, whole) = (self.value(rng, 32), self.value(rng, 32), self.name("t"));
            self.line(&format!("{whole} = struct.make {a}, {b} : {ty}"));
            made.push(whole);
        }
        let (condition, either) = (self.condition(rng, 1), self.name("t"));
        self.line(&format!("{either} = arith.select {condition}, {}, {} : {ty}", made[0], made[1]));
        let left = self.value(rng, 32);
        let predicate = *rng.pick(&PREDICATES);
        let field = *rng.pick(&["x", "y"]);
        for turn in 0..2 {
            let field = if turn == 1 && rng.one_in(4) { *rng.pick(&["x", "y"]) } else { field };
            let held = self.name("v");
            self.line(&format!("{held} = struct.extract {either}, {field} : {ty}"));
            let compared = Compared { width: 32, left: left.clone(), right: held };
            let condition = self.compare(predicate, &compared);
            self.check(&condition);
            self.compared.push(compared);
        }
    }

    /// `any` brought below the length of an array; the verifier knows of no array that it is not empty.
    fn within(&mut self, any: &str, length: &str) -> String {
        let by = if self.contracts {
            let one = self.number(1, 32);
            self.binary("ori", length, &one, 32)
        } else {
            length.to_owned()
        };
        self.binary("remui", any, &by, 32)
    }

    /// The length of an array, and an index that is checked against it later.
    fn length(&mut self, rng: &mut Rng) {
        if self.arrays.is_empty() {
            return self.compute(rng);
        }
        let array = rng.pick(&self.arrays).clone();
        let (zero, length, narrow) = (self.name("x"), self.name("x"), self.name("v"));
        self.line(&format!("{zero} = arith.constant 0 : index"));
        self.line(&format!("{length} = memref.dim {array}, {zero} : memref<?xi32>"));
        self.line(&format!("{narrow} = arith.index_cast {length} : index to i32"));
        let any = self.value(rng, 32);
        let index = if rng.one_in(2) { self.within(&any, &narrow) } else { any };
        self.values.push((narrow.clone(), 32));
        self.values.push((index.clone(), 32));
        self.compared.push(Compared { width: 32, left: index, right: narrow });
    }

    /// A division or remainder of signed numbers, never by zero or -1.
    fn signed_division(&mut self, rng: &mut Rng) {
        let width = *rng.pick(&WIDTHS);
        let left = self.value(rng, width);
        let by = self.number(*rng.pick(&[1, 2, 3, 4, 7, 100, -2, -3, -8]), width);
        let out = self.binary(rng.pick(&["divsi", "remsi"]), &left, &by, width);
        self.values.push((out, width));
    }

    /// An `scf.execute_region`, which may branch and leave early.
    fn execute(&mut self, rng: &mut Rng, depth: u32, helper: bool) {
        let width = *rng.pick(&WIDTHS);
        let out = self.name("w");
        self.line(&format!("{out} = scf.execute_region -> (i{width}) {{"));
        // (its entry needs a label of its own where blocks follow)
        let straight = std::mem::replace(&mut self.straight, false);
        let yields = self.yields.replace(width);
        self.scoped(|f| {
            f.statements(rng, depth + 1, helper);
            f.give(rng);
        });
        (self.straight, self.yields) = (straight, yields);
        self.line("}");
        self.values.push((out, width));
    }

    /// An `affine.for` that carries a value.
    fn affine(&mut self, rng: &mut Rng, depth: u32, helper: bool) {
        let width = *rng.pick(&WIDTHS);
        let first = self.value(rng, width);
        let to = match self.values.iter().find(|(_, w)| *w == 32).map(|(n, _)| n.clone()) {
            Some(value) if rng.one_in(2) => {
                let mask = self.number(7, 32);
                let below = self.binary("andi", &value, &mask, 32);
                let at = self.name("x");
                self.line(&format!("{at} = arith.index_cast {below} : i32 to index"));
                at
            }
            _ => rng.below(7).to_string(),
        };
        let from = *rng.pick(&[0, 0, 1, 2]);
        let (i, acc, out, narrow) = (self.name("i"), self.name("a"), self.name("w"), self.name("v"));
        self.line(&format!("{out} = affine.for {i} = {from} to {to} iter_args({acc} = {first}) -> (i{width}) {{"));
        self.line(&format!("{narrow} = arith.index_cast {i} : index to i32"));
        let straight = std::mem::replace(&mut self.straight, true);
        self.scoped(|f| {
            f.values.push((narrow.clone(), 32));
            f.values.push((acc.clone(), width));
            let lowest = f.number(from, 32);
            f.compared.push(Compared { width: 32, left: narrow.clone(), right: lowest });
            f.statements(rng, depth + 1, helper);
            let next = f.value(rng, width);
            f.line(&format!("affine.yield {next} : i{width}"));
        });
        self.straight = straight;
        self.line("}");
        self.values.push((out, width));
    }

    /// A load from a local, a store to it, or a call that writes it.
    fn memory(&mut self, rng: &mut Rng, calls: bool) {
        if self.slots.is_empty() {
            return self.compute(rng);
        }
        let (slot, width) = rng.pick(&self.slots).clone();
        match rng.below(if calls && width == 32 { 6 } else { 5 }) {
            0..=2 => {
                let name = self.name("m");
                self.line(&format!("{name} = memref.load {slot}[] : memref<i{width}>"));
                self.values.push((name, width));
            }
            3 | 4 => {
                let value = self.value(rng, width);
                self.line(&format!("memref.store {value}, {slot}[] : memref<i{width}>"));
            }
            _ => {
                let value = self.value(rng, width);
                self.line(&format!("func.call @poke({slot}, {value}) : (memref<i32>, i32) -> ()"));
            }
        }
    }

    /// A sum, difference or product with whether it overflowed, which is often checked or branched on.
    fn overflowing(&mut self, rng: &mut Rng) {
        let width = *rng.pick(&WIDTHS);
        let (a, b) = (self.value(rng, width), self.value(rng, width));
        let op = *rng.pick(&["sadd", "uadd", "ssub", "usub", "smul", "umul"]);
        let pair = self.name("p");
        let ty = format!("!llvm.struct<(i{width}, i1)>");
        self.line(&format!("{pair} = \"llvm.intr.{op}.with.overflow\"({a}, {b}) : (i{width}, i{width}) -> {ty}"));
        let (result, overflowed) = (self.name("v"), self.name("o"));
        self.line(&format!("{result} = llvm.extractvalue {pair}[0] : {ty}"));
        self.line(&format!("{overflowed} = llvm.extractvalue {pair}[1] : {ty}"));
        self.values.push((result, width));
        self.values.push((overflowed, 1));
    }

    /// Two values put in a struct and one taken out again.
    fn structure(&mut self, rng: &mut Rng) {
        let (x, y) = (*rng.pick(&WIDTHS), *rng.pick(&WIDTHS));
        let (a, b) = (self.value(rng, x), self.value(rng, y));
        let ty = format!("struct<x: i{x}, y: i{y}>");
        let whole = self.name("t");
        self.line(&format!("{whole} = struct.make {a}, {b} : {ty}"));
        let (field, width) = if rng.one_in(2) { ("x", x) } else { ("y", y) };
        let out = self.name("v");
        self.line(&format!("{out} = struct.extract {whole}, {field} : {ty}"));
        self.values.push((out, width));
    }

    /// To `index` and back, at another width.
    fn index(&mut self, rng: &mut Rng) {
        let (from, to) = (*rng.pick(&WIDTHS), *rng.pick(&WIDTHS));
        let value = self.value(rng, from);
        let (index, out) = (self.name("x"), self.name("v"));
        let unsigned = if rng.one_in(2) { "ui" } else { "" };
        self.line(&format!("{index} = arith.index_cast{unsigned} {value} : i{from} to index"));
        self.line(&format!("{out} = arith.index_cast{unsigned} {index} : index to i{to}"));
        self.values.push((out, to));
    }

    fn statements(&mut self, rng: &mut Rng, depth: u32, helper: bool) {
        for _ in 0..2 + rng.below(if depth == 0 { 8 } else { 3 }) {
            if let Some((flag, _)) = self.values.iter().rev().find(|(_, w)| *w == 1).cloned()
                && rng.one_in(8)
            {
                let truth = self.name("k");
                self.line(&format!("{truth} = arith.constant true"));
                let fine = self.binary("xori", &flag, &truth, 1);
                self.check(&fine);
            }
            match rng.below(40) {
                36..=38 if !self.contracts => {
                    self.again(rng);
                    continue;
                }
                39 if !self.contracts => {
                    self.field_again(rng);
                    continue;
                }
                33..=35 if helper && self.contracts => {
                    self.call(rng);
                    continue;
                }
                28 | 29 if depth < 2 && !self.straight => {
                    self.counted(rng, depth, helper);
                    continue;
                }
                30..=32 if self.contracts && !self.straight => {
                    self.element(rng);
                    continue;
                }
                22 => {
                    self.raw(rng);
                    continue;
                }
                23 => {
                    self.reload(rng, true);
                    continue;
                }
                24 => {
                    self.length(rng);
                    continue;
                }
                25 => {
                    self.signed_division(rng);
                    continue;
                }
                26 if depth < 2 => {
                    self.execute(rng, depth, helper);
                    continue;
                }
                27 if depth < 2 && !self.contracts => {
                    self.affine(rng, depth, helper);
                    continue;
                }
                17 | 18 => {
                    self.memory(rng, true);
                    continue;
                }
                19 => {
                    self.overflowing(rng);
                    continue;
                }
                20 => {
                    if rng.one_in(2) {
                        self.structure(rng);
                    } else {
                        self.index(rng);
                    }
                    continue;
                }
                9..=13 if self.straight => {
                    if depth < 2 {
                        self.scf(rng, depth, helper);
                    }
                    continue;
                }
                16 if depth < 2 && !self.contracts => {
                    self.scf(rng, depth, helper);
                    continue;
                }
                21 if depth < 2 && !self.straight && !self.contracts => {
                    self.switch(rng, depth, helper);
                    continue;
                }
                _ => {}
            }
            match rng.below(16) {
                0..=4 => self.compute(rng),
                5..=7 => {
                    let condition = self.condition(rng, 0);
                    self.check(&condition);
                }
                8 => self.bounded(rng),
                9 | 10 if depth < 3 && !self.straight => self.branch(rng, depth, helper),
                11 if depth < 3 && !self.straight => self.early_return(rng),
                12 | 13 if depth < 2 && !self.straight && !self.contracts => self.count(rng, depth, helper),
                14 if helper => self.call(rng),
                _ => self.compute(rng),
            }
        }
    }

    fn branch(&mut self, rng: &mut Rng, depth: u32, helper: bool) {
        let condition = self.condition(rng, 0);
        self.next += 1;
        let at = self.next;
        let width = *rng.pick(&WIDTHS);
        self.line(&format!("cf.cond_br {condition}, ^then{at}, ^else{at}"));
        for side in ["then", "else"] {
            self.label(&format!("^{side}{at}"));
            self.scoped(|f| {
                f.statements(rng, depth + 1, helper);
                let out = f.value(rng, width);
                f.line(&format!("cf.br ^join{at}({out} : i{width})"));
            });
        }
        let joined = self.name("j");
        self.label(&format!("^join{at}({joined}: i{width})"));
        self.values.push((joined, width));
    }

    fn early_return(&mut self, rng: &mut Rng) {
        let condition = self.condition(rng, 0);
        self.next += 1;
        let at = self.next;
        self.line(&format!("cf.cond_br {condition}, ^leave{at}, ^stay{at}"));
        self.label(&format!("^leave{at}"));
        self.scoped(|f| f.give(rng));
        self.label(&format!("^stay{at}"));
    }

    /// Out of the function, or out of the `scf.execute_region` this is in.
    fn give(&mut self, rng: &mut Rng) {
        let (op, width) = self.yields.map_or(("func.return", 64), |width| ("scf.yield", width));
        let value = self.value(rng, width);
        if self.contracts && self.yields.is_none() {
            if let Some(promise) = self.promise.clone() {
                promise.say(self, &value);
            } else if rng.one_in(3) {
                let other = if rng.one_in(2) { self.constant(rng, width) } else { self.value(rng, width) };
                let holds = self.compare(rng.pick(&PREDICATES), &Compared { width, left: value.clone(), right: other });
                let n = self.number_check();
                self.line(&format!("contract.ensures {holds}, \"check{n}:\""));
            }
        }
        self.line(&format!("{op} {value} : i{width}"));
    }

    /// A loop of a few turns, up or down, that carries a value.
    fn count(&mut self, rng: &mut Rng, depth: u32, helper: bool) {
        let width = *rng.pick(&WIDTHS);
        let carried = self.value(rng, width);
        let up = !rng.one_in(3);
        let step = *rng.pick(&[1, 1, 2, 3]);
        let turns = match self.values.iter().find(|(_, w)| *w == 32).map(|(n, _)| n.clone()) {
            Some(value) if rng.one_in(2) => {
                let mask = self.number(7, 32);
                self.binary("andi", &value, &mask, 32)
            }
            _ => self.number(rng.below(7) as i64, 32),
        };
        let first = self.number(if up { *rng.pick(&[0, 0, 1, -2]) } else { 0 }, 32);
        let (start, end) = if up { (first, turns) } else { (turns, first) };
        let predicate = if up { *rng.pick(&["slt", "sle"]) } else { *rng.pick(&["sgt", "sge"]) };
        let by = self.number(step, 32);
        self.next += 1;
        let at = self.next;
        let (i, acc) = (self.name("i"), self.name("a"));
        self.line(&format!("cf.br ^head{at}({start}, {carried} : i32, i{width})"));
        self.label(&format!("^head{at}({i}: i32, {acc}: i{width})"));
        let go = self.compare(predicate, &Compared { width: 32, left: i.clone(), right: end.clone() });
        self.line(&format!("cf.cond_br {go}, ^body{at}, ^done{at}"));
        self.label(&format!("^body{at}"));
        self.values.push((i.clone(), 32));
        self.values.push((acc.clone(), width));
        self.compared.push(Compared { width: 32, left: i.clone(), right: end });
        self.compared.push(Compared { width: 32, left: i.clone(), right: start });
        self.scoped(|f| {
            f.statements(rng, depth + 1, helper);
            let next = f.value(rng, width);
            let following = f.binary(if up { "addi" } else { "subi" }, &i, &by, 32);
            f.line(&format!("cf.br ^head{at}({following}, {next} : i32, i{width})"));
        });
        self.label(&format!("^done{at}"));
    }

    fn switch(&mut self, rng: &mut Rng, depth: u32, helper: bool) {
        let width = *rng.pick(&WIDTHS);
        let on = self.value(rng, width);
        self.next += 1;
        let at = self.next;
        self.line(&format!("cf.switch {on} : i{width}, [default: ^other{at}, 0: ^zero{at}, 1: ^one{at}]"));
        for side in ["other", "zero", "one"] {
            self.label(&format!("^{side}{at}"));
            self.scoped(|f| {
                if side != "other" {
                    // what the case says is true there
                    let is = f.number(i64::from(side == "one"), width);
                    f.compared.push(Compared { width, left: on.clone(), right: is });
                }
                f.statements(rng, depth + 1, helper);
                f.line(&format!("cf.br ^after{at}"));
            });
        }
        self.label(&format!("^after{at}"));
    }

    /// An `scf.for` or `scf.while` that carries a value.
    fn scf(&mut self, rng: &mut Rng, depth: u32, helper: bool) {
        let width = *rng.pick(&WIDTHS);
        let first = self.value(rng, width);
        let from = self.number(*rng.pick(&[0, 0, 1, -2]), 32);
        let to = match self.values.iter().find(|(_, w)| *w == 32).map(|(n, _)| n.clone()) {
            Some(value) if rng.one_in(2) => {
                let mask = self.number(7, 32);
                self.binary("andi", &value, &mask, 32)
            }
            _ => self.number(rng.below(7) as i64, 32),
        };
        let step = self.number(*rng.pick(&[1, 1, 2, 3]), 32);
        let (i, acc, out) = (self.name("i"), self.name("a"), self.name("w"));
        let counted = rng.one_in(2);
        if counted {
            self.line(&format!("{out} = scf.for {i} = {from} to {to} step {step} : i32 iter_args({acc} = {first}) -> (i{width}) {{"));
        } else {
            let (before, held) = (self.name("i"), self.name("a"));
            let go = self.name("c");
            let out2 = self.name("w");
            self.line(&format!("{out2}, {out} = scf.while ({before} = {from}, {held} = {first}) : (i32, i{width}) -> (i32, i{width}) {{"));
            self.line(&format!("{go} = arith.cmpi slt, {before}, {to} : i32"));
            self.line(&format!("scf.condition({go}) {before}, {held} : i32, i{width}"));
            self.line("} do {");
            self.label(&format!("^bb0({i}: i32, {acc}: i{width})"));
        }
        let straight = std::mem::replace(&mut self.straight, true);
        self.scoped(|f| {
            f.values.push((i.clone(), 32));
            f.values.push((acc.clone(), width));
            f.compared.push(Compared { width: 32, left: i.clone(), right: to.clone() });
            f.compared.push(Compared { width: 32, left: i.clone(), right: from.clone() });
            f.statements(rng, depth + 1, helper);
            let next = f.value(rng, width);
            if counted {
                f.line(&format!("scf.yield {next} : i{width}"));
            } else {
                let following = f.binary("addi", &i, &step, 32);
                f.line(&format!("scf.yield {following}, {next} : i32, i{width}"));
            }
        });
        self.straight = straight;
        self.line("}");
        self.values.push((out, width));
    }

    /// A loop whose counter is a local, going towards a limit: what the verifier finds a measure for itself. It may say an
    /// invariant, at the top of its header.
    fn counted(&mut self, rng: &mut Rng, depth: u32, helper: bool) {
        let up = !rng.one_in(3);
        let turns = match self.values.iter().find(|(_, w)| *w == 32).map(|(n, _)| n.clone()) {
            Some(value) if rng.one_in(2) => {
                let mask = self.number(7, 32);
                self.binary("andi", &value, &mask, 32)
            }
            _ => self.number(rng.below(7) as i64, 32),
        };
        let predicate = if up { *rng.pick(&["slt", "slt", "sle", "ult", "ne"]) } else { *rng.pick(&["sgt", "sgt", "sge", "ugt", "ne"]) };
        // (`ne` is met only going towards the limit, which may be 0)
        let first = self.number(if up && predicate != "ne" { *rng.pick(&[0, 0, 1, -2]) } else { 0 }, 32);
        let (start, end) = if up { (first, turns) } else { (turns, first) };
        // (a longer step could pass over the limit of `ne`, or past 0 as unsigned)
        let by = self.number(if matches!(predicate, "ne" | "ugt") { 1 } else { *rng.pick(&[1, 1, 2, 3]) }, 32);
        let slot = self.name("s");
        self.line(&format!("{slot} = memref.alloca() : memref<i32>"));
        self.line(&format!("memref.store {start}, {slot}[] : memref<i32>"));
        self.next += 1;
        let at = self.next;
        self.line(&format!("cf.br ^head{at}"));
        self.label(&format!("^head{at}"));
        if self.contracts && rng.one_in(2) {
            self.line("scf.execute_region {");
            let marker = self.name("k");
            self.line(&format!("{marker} = \"arith.constant\"() {{value = true, loopChecks}} : () -> i1"));
            let held = self.name("m");
            self.line(&format!("{held} = memref.load {slot}[] : memref<i32>"));
            let bound = if rng.one_in(2) { start.clone() } else { end.clone() };
            let holds = self.compare(rng.pick(&PREDICATES), &Compared { width: 32, left: held, right: bound });
            let n = self.number_check();
            self.line(&format!("contract.requires {holds}, \"check{n}:\""));
            self.line("scf.yield");
            self.line("}");
        }
        let i = self.name("m");
        self.line(&format!("{i} = memref.load {slot}[] : memref<i32>"));
        let go = self.compare(predicate, &Compared { width: 32, left: i.clone(), right: end.clone() });
        self.line(&format!("cf.cond_br {go}, ^body{at}, ^done{at}"));
        self.label(&format!("^body{at}"));
        self.scoped(|f| {
            f.values.push((i.clone(), 32));
            f.compared.push(Compared { width: 32, left: i.clone(), right: end.clone() });
            f.compared.push(Compared { width: 32, left: i.clone(), right: start.clone() });
            // what a pass may work out about a counter from where it started, true or not
            if rng.one_in(2) {
                let against = Compared { width: 32, left: i.clone(), right: start.clone() };
                let holds = f.compare(rng.pick(&["sle", "sge", "ule", "uge"]), &against);
                f.check(&holds);
            }
            f.statements(rng, depth + 1, helper);
            let held = f.name("m");
            f.line(&format!("{held} = memref.load {slot}[] : memref<i32>"));
            let following = f.binary(if up { "addi" } else { "subi" }, &held, &by, 32);
            f.line(&format!("memref.store {following}, {slot}[] : memref<i32>"));
            f.line(&format!("cf.br ^head{at}"));
        });
        self.label(&format!("^done{at}"));
        // where the counter ended, against its limits: often not where it looks to be
        if rng.one_in(2) {
            let last = self.name("m");
            self.line(&format!("{last} = memref.load {slot}[] : memref<i32>"));
            let compared = Compared { width: 32, left: last.clone(), right: if rng.one_in(2) { start } else { end } };
            let holds = self.compare(rng.pick(&["sle", "sge", "ule", "uge", "eq"]), &compared);
            self.check(&holds);
            self.values.push((last, 32));
            self.compared.push(compared);
        }
    }

    /// A store into an array at an index that may be outside it, sometimes behind a test that may not be enough.
    fn element(&mut self, rng: &mut Rng) {
        let Some(array) = self.arrays.first().cloned() else { return self.compute(rng) };
        let (zero, length, narrow) = (self.name("x"), self.name("x"), self.name("v"));
        self.line(&format!("{zero} = arith.constant 0 : index"));
        self.line(&format!("{length} = memref.dim {array}, {zero} : memref<?xi32>"));
        self.line(&format!("{narrow} = arith.index_cast {length} : index to i32"));
        let any = self.value(rng, 32);
        let index = match rng.below(4) {
            0 => self.within(&any, &narrow),
            1 => {
                let mask = self.number(*rng.pick(&[0, 1, 3, 7]), 32);
                self.binary("andi", &any, &mask, 32)
            }
            _ => any,
        };
        let value = self.value(rng, 32);
        let after = (!rng.one_in(3)).then(|| {
            let test = self.compare(rng.pick(&["ult", "ult", "ult", "ule", "slt", "ne"]), &Compared { width: 32, left: index.clone(), right: narrow.clone() });
            self.next += 1;
            let at = self.next;
            self.line(&format!("cf.cond_br {test}, ^in{at}, ^after{at}"));
            self.label(&format!("^in{at}"));
            at
        });
        let to = self.name("x");
        self.line(&format!("{to} = arith.index_castui {index} : i32 to index"));
        let n = self.number_check();
        self.line(&format!("memref.store {value}, {array}[{to}] : memref<?xi32> // check{n}:"));
        if let Some(at) = after {
            self.line(&format!("cf.br ^after{at}"));
            self.label(&format!("^after{at}"));
        }
        self.compared.push(Compared { width: 32, left: index, right: narrow });
    }

    fn call(&mut self, rng: &mut Rng) {
        let (a, b) = (self.value(rng, 32), self.value(rng, 32));
        let name = self.name("r");
        self.line(&format!("{name} = func.call @helper({a}, {b}) : (i32, i32) -> i64"));
        self.values.push((name, 64));
    }
}

/// A `post` of the helper: its result against one of its parameters or a number.
#[derive(Clone)]
struct Promise {
    predicate: &'static str,
    against: Against,
    number: u32,
}

#[derive(Clone, Copy)]
enum Against {
    Param(&'static str),
    Number(i64),
}

impl Promise {
    fn say(&self, f: &mut Function, result: &str) {
        let right = match self.against {
            // (the result has 64 bits and a parameter 32)
            Against::Param(name) => {
                let wide = f.name("v");
                f.line(&format!("{wide} = arith.extsi {name} : i32 to i64"));
                wide
            }
            Against::Number(n) => f.number(n, 64),
        };
        let holds = f.compare(self.predicate, &Compared { width: 64, left: result.to_owned(), right });
        f.line(&format!("contract.ensures {holds}, \"check{}:\"", self.number));
    }
}

/// The text of a program: `@f(%a: i32, %b: i32, %c: i8, %d: i64) -> i64`, maybe with a helper it calls. With `contracts`,
/// `@f` also takes `%s: memref<?xi32>`, and `@run` of the four numbers and a length calls it with an array of that length.
pub(crate) fn program(rng: &mut Rng, contracts: bool) -> String {
    let mut checks = 0;
    let mut text = String::from("func.func @poke(%m: memref<i32> {mut, dereferenceable = 4}, %v: i32) {\n  memref.store %v, %m[] : memref<i32>\n  func.return\n}\n");
    let helper = rng.one_in(3);
    if helper {
        let params: [(&str, u32); 2] = [("%a", 32), ("%b", 32)];
        let mut f = Function { contracts, values: params.iter().map(|&(n, w)| (n.to_owned(), w)).collect(), ..Function::default() };
        // said at the top of the body and again in a function of its own, which callers read
        let mut pre = None;
        if contracts && rng.one_in(2) {
            let (predicate, left, bound) = (*rng.pick(&PREDICATES), *rng.pick(&["%a", "%b"]), *rng.pick(&SMALL));
            pre = Some((predicate, left, bound, f.number_check()));
        }
        if contracts && rng.one_in(2) {
            let against = if rng.one_in(2) { Against::Param(rng.pick(&["%a", "%b"])) } else { Against::Number(*rng.pick(&SMALL)) };
            f.promise = Some(Promise { predicate: rng.pick(&PREDICATES), against, number: f.number_check() });
        }
        let said = |f: &mut Function| {
            if let Some((predicate, left, bound, n)) = pre {
                let right = f.number(bound, 32);
                let holds = f.compare(predicate, &Compared { width: 32, left: left.to_owned(), right });
                f.line(&format!("contract.requires {holds}, \"check{n}:\""));
            }
        };
        said(&mut f);
        f.slots(rng);
        f.statements(rng, 0, false);
        f.give(rng);
        let mut attributes = Vec::new();
        if pre.is_some() {
            attributes.push("contract_pre = @helper_pre");
        }
        if f.promise.is_some() {
            attributes.push("contract_post = @helper_post");
        }
        // (followed into its body where it is called, or else known by its contract)
        if rng.one_in(3) {
            attributes.push("inlinehint");
        }
        let attributes = if attributes.is_empty() { String::new() } else { format!(" attributes {{{}}}", attributes.join(", ")) };
        let _ = write!(text, "func.func @helper(%a: i32, %b: i32) -> i64{attributes} {{\n{}}}\n", f.text);
        checks = f.checks;
        if pre.is_some() {
            let mut g = Function::default();
            said(&mut g);
            let _ = write!(text, "func.func private @helper_pre(%a: i32, %b: i32) attributes {{contract_of = @helper}} {{\n{}  func.return\n}}\n", g.text);
        }
        if let Some(promise) = &f.promise {
            let mut g = Function::default();
            promise.say(&mut g, "%result");
            let _ = write!(
                text,
                "func.func private @helper_post(%a: i32, %b: i32, %result: i64) attributes {{contract_of = @helper}} {{\n{}  func.return\n}}\n",
                g.text
            );
        }
    }
    let params: [(&str, u32); 4] = [("%a", 32), ("%b", 32), ("%c", 8), ("%d", 64)];
    let mut f = Function { contracts, checks, values: params.iter().map(|&(n, w)| (n.to_owned(), w)).collect(), ..Function::default() };
    if contracts {
        f.arrays.push("%s".to_owned());
        for _ in 0..rng.below(3) {
            let &(name, width) = rng.pick(&params);
            let right = f.constant(rng, width);
            let holds = f.compare(rng.pick(&PREDICATES), &Compared { width, left: name.to_owned(), right });
            f.line(&format!("contract.requires {holds}, \"pre:\""));
        }
    }
    f.slots(rng);
    f.statements(rng, 0, helper);
    f.give(rng);
    let slice = if contracts { ", %s: memref<?xi32> {mut}" } else { "" };
    let _ = write!(text, "func.func @f(%a: i32, %b: i32, %c: i8, %d: i64{slice}) -> i64 {{\n{}}}\n", f.text);
    if contracts {
        text.push_str(
            "func.func @run(%a: i32, %b: i32, %c: i8, %d: i64, %n: i32) -> i64 {\n  %x = arith.index_cast %n : i32 to index\n  \
             %s = memref.alloc(%x) : memref<?xi32>\n  %r = func.call @f(%a, %b, %c, %d, %s) : (i32, i32, i8, i64, memref<?xi32>) -> i64\n  memref.dealloc %s : memref<?xi32>\n  func.return %r : i64\n}\n",
        );
    }
    text
}

/// Numbers for `@f`, most of them small or at the ends of their widths.
pub(crate) fn inputs(rng: &mut Rng) -> Vec<[Value; 4]> {
    let mut one = |width: u32| -> Value {
        let min = i64::MIN >> (64 - width);
        let max = i64::MAX >> (64 - width);
        let value = match rng.below(4) {
            0 => *rng.pick(&SMALL),
            1 => *rng.pick(&[min, max, min + 1, max - 1]),
            2 => rng.below(17) as i64 - 8,
            _ => (rng.next() as i64) >> (64 - width),
        };
        Value::Int(i128::from(value) as _)
    };
    (0..48).map(|_| [one(32), one(32), one(8), one(64)]).collect()
}
