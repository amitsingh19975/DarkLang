//! `cse`: an op that computes what an earlier op of its block already computed is that op.
//!
//! Pure ops with no region (arithmetic, constants, calls to pure functions marked by `purity`): two
//! with the same name, operands, attributes and result types are one. Within a block; the blocks
//! `simplify-cfg` merges are long. Commutative ops match with their operands in either order.

use ahash::AHashMap;

use crate::parser::{
    ir::{
        flags::OpFlags,
        ids::{AttrId, OpId, TypeId, ValueId},
        module::Module,
        op::RegionKind,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassResult},
};
use dark_lang_common::value_store::StringLiteralId;

#[derive(Clone, Copy, Default)]
pub struct CsePass;

#[derive(PartialEq, Eq, Hash)]
struct Key {
    name: StringLiteralId,
    operands: Vec<ValueId>,
    attrs: AttrId,
    types: Vec<TypeId>,
}

fn key_of(module: &Module, op: OpId) -> Option<Key> {
    let data = module.op(op);
    let flags = data.flags;
    if !(flags.contains(OpFlags::PURE) || flags.contains(OpFlags::IS_CONST))
        || flags.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH)
        || !data.regions.is_empty()
        || data.results.is_empty()
    {
        return None;
    }
    let mut operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
    if flags.contains(OpFlags::COMMUTATIVE) && operands.len() == 2 {
        let (a, b) = (dark_lang_adt::arena::ArenaKey::index(operands[0]), dark_lang_adt::arena::ArenaKey::index(operands[1]));
        if b < a {
            operands.swap(0, 1);
        }
    }
    Some(Key {
        name: data.name,
        operands,
        attrs: data.attrs,
        types: data.results.iter().map(|(v, _)| module.value(*v).ty).collect(),
    })
}

impl Pass for CsePass {
    fn name(&self) -> &'static str {
        "cse"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let regions: Vec<_> = {
            let module = cx.module();
            ops_under(module, target)
                .into_iter()
                .flat_map(|op| module.op(op).regions.iter().copied().collect::<Vec<_>>())
                .filter(|&r| matches!(module.region(r).kind, RegionKind::SsaCfg | RegionKind::Callable))
                .collect()
        };
        let mut ed = cx.edit()?;
        let mut shared = 0u64;
        for r in regions {
            let blocks: Vec<_> = ed.module().region(r).blocks.to_vec();
            for b in blocks {
                let mut seen: AHashMap<Key, OpId> = AHashMap::new();
                let ops: Vec<OpId> = ed.module().block_ops(b).collect();
                for op in ops {
                    let Some(key) = key_of(ed.module(), op) else { continue };
                    match seen.get(&key) {
                        Some(&earlier) => {
                            let pairs: Vec<(ValueId, ValueId)> = ed
                                .module()
                                .op(op)
                                .results
                                .iter()
                                .zip(ed.module().op(earlier).results.iter())
                                .map(|((a, _), (b, _))| (*a, *b))
                                .collect();
                            for (old, new) in pairs {
                                ed.replace_all_uses(old, new);
                            }
                            ed.erase_op(op);
                            shared += 1;
                        }
                        None => {
                            seen.insert(key, op);
                        }
                    }
                }
            }
        }
        cx.stat("shared", shared);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn after(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    #[test]
    fn equal_pure_ops_are_one_even_with_swapped_operands() {
        let text = after(
            "func.func @f(%a: i32, %b: i32) -> i32 {\n %x = arith.addi %a, %b : i32\n %y = arith.addi %b, %a : i32\n %z = arith.subi %a, %b : i32\n %w = arith.subi %b, %a : i32\n \
             %s = arith.addi %x, %y : i32\n %t = arith.addi %z, %w : i32\n %r = arith.addi %s, %t : i32\n func.return %r : i32\n}",
            "cse, verify-structure, verify-types",
        );
        // x == y, but z != w
        assert_eq!(text.matches("arith.subi").count(), 2, "{text}");
        assert_eq!(text.matches("arith.addi %a, %b").count() + text.matches("arith.addi %b, %a").count(), 1, "{text}");
    }

    #[test]
    fn pure_calls_are_shared_once_purity_has_marked_them() {
        let src = "func.func @norm(%a: i32, %b: i32) -> i32 attributes {pure} {\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}\n\
            func.func @f(%a: i32, %b: i32) -> i32 {\n %x = func.call @norm(%a, %b) : (i32, i32) -> i32\n %y = func.call @norm(%a, %b) : (i32, i32) -> i32\n %r = arith.addi %x, %y : i32\n func.return %r : i32\n}";
        let text = after(src, "purity, cse, verify-structure, verify-types");
        assert_eq!(text.matches("func.call @norm").count(), 1, "{text}");
    }

    #[test]
    fn an_op_with_an_effect_is_not_shared() {
        let text = after("func.func @f(%m: memref<4xi32>, %i: index) -> i32 {\n %a = memref.load %m[%i] : memref<4xi32>\n %b = memref.load %m[%i] : memref<4xi32>\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}", "cse, verify-structure, verify-types");
        assert_eq!(text.matches("memref.load").count(), 2, "{text}");
    }
}
