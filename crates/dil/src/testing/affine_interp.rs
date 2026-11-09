#![allow(dead_code)] // the interpreter is kept for the tests that will check the affine passes against it
//! A small interpreter for the affine subset, to check that a loop transformation leaves what the program computes alone: the
//! memory a function ends with is compared before and after the passes.
//!
//! It runs the first function of a module. Each `memref` parameter of static shape is filled with numbers made from its index; a
//! float parameter is 1.5, an integer or `index` one is 7. It knows `affine.for` (constant or value bounds), `affine.load`,
//! `affine.store`, `affine.apply`, `affine.min`, `affine.max` and the `arith` ops on `index` and `f32`/`f64`; anything else panics,
//! so a program that uses what it does not know is not taken for a clean one.

use ahash::AHashMap;

use crate::parser::{
    dialects::affine::{AffineMapId, AffineStore},
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, ValueId},
        module::Module,
        types::Type,
    },
    rewrite::Matchers,
};

#[derive(Clone, Copy, Debug)]
enum Val {
    I(i64),
    F(f64),
}

struct Interp<'a> {
    module: &'a Module,
    ctx: &'a Context,
    store: std::sync::Arc<AffineStore>,
    env: AHashMap<ValueId, Val>,
    memory: AHashMap<ValueId, (Vec<f64>, Vec<i64>)>,
}

/// The first function with a body, run: the memories of its `memref` parameters at the end, in order.
pub fn run(module: &Module, ctx: &Context) -> Vec<Vec<f64>> {
    let func = module.intern_string("func.func");
    let f = module
        .ops
        .iter()
        .find(|(id, op)| op.name == func && !module.op(*id).regions.is_empty())
        .map(|(id, _)| id)
        .expect("a function with a body");
    let mut it = Interp {
        module,
        ctx,
        store: ctx.extension::<AffineStore>(),
        env: AHashMap::new(),
        memory: AHashMap::new(),
    };
    let entry = *module
        .region(module.op(f).regions[0])
        .blocks
        .first()
        .expect("an entry block");
    let mut order = Vec::new();
    for (i, &arg) in module.block(entry).args.iter().enumerate() {
        match ctx.get_type(module.value(arg).ty.base()) {
            Some(Type::Memref { dims, .. }) => {
                let shape: Vec<i64> = dims
                    .iter()
                    .map(|d| d.value().expect("a static shape") as i64)
                    .collect();
                let len: i64 = shape.iter().product();
                let data = (0..len)
                    .map(|k| ((k as u64 * 2654435761 + 97 * i as u64) % 1000) as f64 / 10.0)
                    .collect();
                it.memory.insert(arg, (data, shape));
                order.push(arg);
            }
            Some(Type::Float(_)) => {
                it.env.insert(arg, Val::F(1.5 + i as f64));
            }
            _ => {
                it.env.insert(arg, Val::I(7));
            }
        }
    }
    it.block(entry);
    order
        .into_iter()
        .map(|a| it.memory.remove(&a).expect("its memory").0)
        .collect()
}

impl Interp<'_> {
    fn eval(&self, v: ValueId) -> Val {
        if let Some(&x) = self.env.get(&v) {
            return x;
        }
        let m = Matchers::new(self.module, self.ctx);
        if let Some(n) = m.const_int(v) {
            return Val::I(n as i64);
        }
        if let Some(x) = m.const_float(v) {
            return Val::F(x);
        }
        panic!("a value the interpreter does not have");
    }

    fn int(&self, v: ValueId) -> i64 {
        match self.eval(v) {
            Val::I(n) => n,
            Val::F(_) => panic!("a float where an index is wanted"),
        }
    }

    fn float(&self, v: ValueId) -> f64 {
        match self.eval(v) {
            Val::F(x) => x,
            Val::I(n) => n as f64,
        }
    }

    fn block(&mut self, block: crate::parser::ir::ids::BlockId) {
        let ops: Vec<OpId> = self.module.block_ops(block).collect();
        for op in ops {
            self.op(op);
        }
    }

    fn map_values(&self, op: OpId, skip: usize) -> Vec<i64> {
        let m = Matchers::new(self.module, self.ctx);
        let Some(AttrValue::Dialect { payload, .. }) = m.attr(op, "map").cloned() else {
            panic!("no map")
        };
        let (_, id) = payload.to_u32s();
        let id = AffineMapId::new(id as i32);
        let map = self.store.map(id).clone();
        let operands: Vec<i64> = self
            .module
            .op(op)
            .operands
            .iter()
            .skip(skip)
            .map(|u| self.int(u.value))
            .collect();
        let (dims, symbols) = operands.split_at(map.dims as usize);
        self.store
            .eval_map(id, dims, symbols)
            .expect("a map that evaluates")
    }

    fn element(&self, memref: ValueId, indices: &[i64]) -> usize {
        let shape = &self.memory[&memref].1;
        assert_eq!(shape.len(), indices.len(), "a subscript for each dimension");
        let mut at = 0i64;
        for (i, (&idx, &extent)) in indices.iter().zip(shape).enumerate() {
            assert!(
                (0..extent).contains(&idx),
                "subscript {i} is {idx}, outside 0..{extent}"
            );
            at = at * extent + idx;
        }
        at as usize
    }

    fn op(&mut self, op: OpId) {
        let module = self.module;
        let name = module.get_string(module.op(op).name);
        let operands: Vec<ValueId> = module.op(op).operands.iter().map(|u| u.value).collect();
        let result = module.op(op).results.first().map(|(v, _)| *v);
        match name {
            "affine.for" => {
                let m = Matchers::new(module, self.ctx);
                let mut from = operands.iter();
                let mut bound = |key: &str, it: &Self| -> i64 {
                    match m.attr(op, key) {
                        Some(_) => m
                            .int_attr(op, key)
                            .and_then(|n| n.to_i64())
                            .expect("a constant bound"),
                        None => it.int(*from.next().expect("a bound operand")),
                    }
                };
                let (lower, upper) = (bound("lower_bound", self), bound("upper_bound", self));
                let step = m
                    .int_attr(op, "step")
                    .and_then(|n| n.to_i64())
                    .expect("a step");
                let region = module.op(op).regions[0];
                let body = *module.region(region).blocks.first().expect("a body");
                let iv = module.block(body).args[0];
                let mut i = lower;
                while i < upper {
                    self.env.insert(iv, Val::I(i));
                    self.block(body);
                    i += step;
                }
            }
            "affine.yield" | "func.return" => {}
            "affine.apply" => {
                let v = self.map_values(op, 0);
                self.env.insert(result.expect("a result"), Val::I(v[0]));
            }
            "affine.min" => {
                let v = self.map_values(op, 0);
                self.env.insert(
                    result.expect("a result"),
                    Val::I(*v.iter().min().expect("a result")),
                );
            }
            "affine.max" => {
                let v = self.map_values(op, 0);
                self.env.insert(
                    result.expect("a result"),
                    Val::I(*v.iter().max().expect("a result")),
                );
            }
            "affine.load" => {
                let indices = self.map_values(op, 1);
                let at = self.element(operands[0], &indices);
                self.env.insert(
                    result.expect("a result"),
                    Val::F(self.memory[&operands[0]].0[at]),
                );
            }
            "affine.store" => {
                let indices = self.map_values(op, 2);
                let at = self.element(operands[1], &indices);
                let value = self.float(operands[0]);
                self.memory.get_mut(&operands[1]).expect("a memory").0[at] = value;
            }
            "arith.constant" => {}
            "arith.addf" | "arith.subf" | "arith.mulf" => {
                let (a, b) = (self.float(operands[0]), self.float(operands[1]));
                let r = match name {
                    "arith.addf" => a + b,
                    "arith.subf" => a - b,
                    _ => a * b,
                };
                self.env.insert(result.expect("a result"), Val::F(r));
            }
            "arith.addi" | "arith.subi" | "arith.muli" => {
                let (a, b) = (self.int(operands[0]), self.int(operands[1]));
                let r = match name {
                    "arith.addi" => a + b,
                    "arith.subi" => a - b,
                    _ => a * b,
                };
                self.env.insert(result.expect("a result"), Val::I(r));
            }
            other => panic!("the interpreter does not know `{other}`"),
        }
    }
}
