//! Copying the subtree of an op from one module into another. **A prototype** for running passes
//! on functions in parallel; the cost experiment at the bottom measured it (see the memory note
//! `parallel-passes`), and the copy back into the big module is too slow to use as it is.
//!
//! The way to run a pass on several functions at once: a function is isolated from above, so a copy
//! of it in a small module of its own can be edited on its own thread, and copied back. Ids are
//! numbers into the arenas of one module, so the copy gives every op, region, block and value a new
//! one, and the source spans are interned again in the destination.

use ahash::AHashMap;
use smallvec::smallvec;

use super::{
    ids::{BlockId, OpId, RegionId, ValueId},
    loc::{LocId, TokenSpanIndex},
    module::Module,
    op::{Block, Op, Param, Region, Successor, Use},
    value::{Value, ValueDef},
};
use dark_lang_common::index::Index;

#[derive(Default)]
struct Maps {
    ops: AHashMap<OpId, OpId>,
    regions: AHashMap<RegionId, RegionId>,
    blocks: AHashMap<BlockId, BlockId>,
    values: AHashMap<ValueId, ValueId>,
}

fn span(src: &Module, dst: &mut Module, index: TokenSpanIndex) -> TokenSpanIndex {
    if index.is_valid() {
        dst.intern_token_span(src.get_token_span(index))
    } else {
        index
    }
}

impl Module {
    /// Copies `root` and everything under it into `dst`. The copy is not in a block: put it
    /// somewhere with `append_op` or `insert_op_before`. Locations are not carried over (a pass
    /// that edits a copy does not look at them).
    ///
    /// `root` must be isolated from above: a value used inside it must be defined inside it.
    pub fn copy_subtree_to(&self, dst: &mut Module, root: OpId) -> OpId {
        let mut maps = Maps::default();
        let mut pending = vec![root];
        let mut order: Vec<OpId> = Vec::new();
        let mut blocks: Vec<BlockId> = Vec::new();

        // everything gets its copy first, so that a use may come before its definition
        while let Some(op) = pending.pop() {
            order.push(op);
            let new = self.shell(dst, op);
            maps.ops.insert(op, new);
            let results = self.op(op).results.clone();
            for (v, s) in results {
                let value = self.copy_value(dst, v, ValueDef::OpResult { op: new });
                maps.values.insert(v, value);
                let at = dst.op(new).results.len();
                let s = span(self, dst, s);
                dst.op_mut(new).results.push((value, s));
                let _ = at;
            }
            for &r in &self.op(op).regions {
                let old = self.region(r);
                let ret_span = span(self, dst, old.ret_span);
                let nr = dst.add_region(Region {
                    blocks: smallvec![],
                    kind: old.kind,
                    parent: new,
                    params: Vec::new(),
                    ret_span,
                });
                maps.regions.insert(r, nr);
                for p in &old.params {
                    let value = self.copy_value(dst, p.value, self.value(p.value).def);
                    maps.values.insert(p.value, value);
                }
                for &b in &old.blocks {
                    let ob = self.block(b);
                    let label_span = span(self, dst, ob.label_span);
                    let nb = dst.add_block(Block {
                        label: ob.label,
                        label_span,
                        args: smallvec![],
                        head: OpId::INVALID,
                        tail: OpId::INVALID,
                        preds: Vec::new(),
                        attrs: ob.attrs,
                        parent: nr,
                    });
                    maps.blocks.insert(b, nb);
                    dst.region_mut(nr).blocks.push(nb);
                    for (i, &arg) in ob.args.iter().enumerate() {
                        let value = self.copy_value(
                            dst,
                            arg,
                            ValueDef::BlockArg {
                                block: nb,
                                index: i as u32,
                            },
                        );
                        maps.values.insert(arg, value);
                        dst.block_mut(nb).args.push(value);
                    }
                    blocks.push(b);
                    pending.extend(self.block_ops(b));
                }
                dst.op_mut(new).regions.push(nr);
            }
        }

        // what points at other things, and the order of the ops in their blocks
        for &op in &order {
            let new = maps.ops[&op];
            let old = self.op(op);
            let operands: Vec<Use> = old
                .operands
                .iter()
                .map(|u| Use {
                    value: maps.values.get(&u.value).copied().unwrap_or(u.value),
                    span: span(self, dst, u.span),
                })
                .collect();
            let successors: Vec<Successor> = old
                .successors
                .iter()
                .map(|s| Successor {
                    block: maps.blocks.get(&s.block).copied().unwrap_or(s.block),
                    args: s
                        .args
                        .iter()
                        .map(|u| Use {
                            value: maps.values.get(&u.value).copied().unwrap_or(u.value),
                            span: span(self, dst, u.span),
                        })
                        .collect(),
                    span: span(self, dst, s.span),
                })
                .collect();
            let data = dst.op_mut(new);
            data.operands = operands.into();
            data.successors = successors.into();
        }
        for &r in order.iter().flat_map(|&op| self.op(op).regions.iter()) {
            let nr = maps.regions[&r];
            for p in &self.region(r).params {
                let param = Param {
                    value: maps.values[&p.value],
                    value_span: span(self, dst, p.value_span),
                    ty: p.ty,
                    ty_span: span(self, dst, p.ty_span),
                    attrs: p.attrs,
                };
                dst.region_mut(nr).params.push(param);
            }
        }
        for &b in &blocks {
            let nb = maps.blocks[&b];
            for op in self.block_ops(b) {
                dst.append_op(nb, maps.ops[&op]);
            }
        }
        maps.ops[&root]
    }

    /// A copy of `op` with nothing in it that names another op, region, block or value.
    fn shell(&self, dst: &mut Module, op: OpId) -> OpId {
        let old = self.op(op);
        let mut new = Op::new(old.name);
        new.op_id = old.op_id;
        new.name_span = span(self, dst, old.name_span);
        new.dialect = old.dialect;
        new.attrs = old.attrs;
        new.loc = LocId::INVALID;
        new.sym_name = old.sym_name;
        new.payload = old.payload;
        new.flags = old.flags;
        dst.add_op(new)
    }

    fn copy_value(&self, dst: &mut Module, v: ValueId, def: ValueDef) -> ValueId {
        let old = self.value(v);
        let ty_span = span(self, dst, old.ty_span);
        let name_span = span(self, dst, old.name_span);
        dst.add_value(Value {
            ty: old.ty,
            ty_span,
            def,
            name: old.name,
            name_span,
            // a location names a table of the module it was made in
            loc: crate::parser::ir::loc::LocId::INVALID,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Instant};

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
    use rayon::prelude::*;

    use crate::{
        parser::{
            ir::{ids::OpId, module::Module},
            pass::PassManager,
            passes::simplify,
        },
        testing::convert::run,
    };

    fn functions(module: &Module) -> Vec<OpId> {
        module.block_ops(module.module_block()).collect()
    }

    #[test]
    fn a_copied_function_prints_as_the_original() {
        let src = "func.func @f(%a: i32, %b: i32) -> i32 {\n %c = arith.addi %a, %b : i32\n cf.cond_br %c0, ^x(%c : i32), ^y\n^x(%v: i32):\n func.return %v : i32\n^y:\n func.return %a : i32\n}";
        let src = src
            .replace("%c0", "%t")
            .replace("(%a: i32, %b: i32)", "(%a: i32, %b: i32, %t: i1)");
        let c = run(&src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let mut sub = Module::new(
            c.module.buf.clone(),
            c.module.loc_reg.clone(),
            c.module.target.triple.clone(),
        );
        let f = functions(&c.module)[0];
        let copy = c.module.copy_subtree_to(&mut sub, f);
        let block = sub.module_block();
        sub.append_op(block, copy);
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &sub)
            .unwrap();
        assert_eq!(text, c.text, "the copy differs");
    }

    /// `DIL_BIG=file cargo test --release -p dark-lang-dil extract::tests::cost -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn cost() {
        let path = std::env::var("DIL_BIG").expect("DIL_BIG names a .dil file");
        let src = std::fs::read_to_string(path).unwrap();
        let consumer: Arc<dyn Consumer> = StringConsumer::new();
        let codes = dark_lang_diagnostics::code_registry();

        // the baseline: simplify over the whole module
        let mut base = run(&src);
        let t = Instant::now();
        PassManager::new()
            .add(simplify())
            .run(&base.ctx, &mut base.module, &consumer, &codes)
            .unwrap();
        let sequential = t.elapsed();
        drop(base);

        let mut c = run(&src);
        let funcs = functions(&c.module);
        let chunk = funcs.len().div_ceil(rayon::current_num_threads() * 4);

        let t = Instant::now();
        let mut subs: Vec<(Module, Vec<OpId>)> = funcs
            .par_chunks(chunk)
            .map(|fs| {
                let mut sub = Module::new(
                    c.module.buf.clone(),
                    c.module.loc_reg.clone(),
                    c.module.target.triple.clone(),
                );
                sub.target = c.module.target.clone();
                let block = sub.module_block();
                let copies = fs
                    .iter()
                    .map(|&f| {
                        let copy = c.module.copy_subtree_to(&mut sub, f);
                        sub.append_op(block, copy);
                        copy
                    })
                    .collect();
                (sub, copies)
            })
            .collect();
        let extract = t.elapsed();

        let t = Instant::now();
        subs.par_iter_mut().for_each(|(sub, _)| {
            PassManager::new()
                .add(simplify())
                .run(&c.ctx, sub, &consumer, &codes)
                .unwrap();
        });
        let parallel = t.elapsed();

        let t = Instant::now();
        let mut anchors: Vec<OpId> = Vec::new();
        for &old in &funcs {
            anchors.push(c.module.op(old).next);
            c.module.remove_op(old);
        }
        let removal = t.elapsed();
        let t = Instant::now();
        let block = c.module.module_block();
        let mut total = 0usize;
        for (sub, copies) in &subs {
            for &copy in copies {
                let new = sub.copy_subtree_to(&mut c.module, copy);
                c.module.append_op(block, new);
                total += 1;
            }
        }
        let copy_back = t.elapsed();
        let merge = removal + copy_back;
        eprintln!(
            " merge: removing the old functions {removal:?}, copying the new ones back {copy_back:?}"
        );
        eprintln!(
            "{} functions, {} chunks\n sequential simplify   {sequential:?}\n extract (parallel)    {extract:?}\n simplify (parallel)   {parallel:?}\n merge (sequential)    {merge:?}\n extract+simplify+merge {:?}",
            total,
            subs.len(),
            extract + parallel + merge
        );
    }
}
