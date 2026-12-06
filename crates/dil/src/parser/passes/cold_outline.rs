//! Cold-Path Outlining (`cold-outline`).
//!
//! Outlines trap / panic basic blocks (`cf.panic` or `llvm.unreachable`) with >= `MIN_COLD_OPS`
//! ops and <= `MAX_LIVE_INS` live-in scalar/pointer values into standalone
//! `func.func private @__cold_trap_N(...) attributes {cold, noinline}` helpers.
//!
//! Benefits:
//! - Shrinks hot functions below the inliner's cost budget so callers can inline them without
//!   duplicating panic/formatting code at every call site.
//! - Keeps cold error-formatting ops out of the hot instruction cache and reduces register
//!   pressure on the hot path.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index as _;
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        flags::OpFlags,
        ids::{BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Param, RegionKind},
        types::{Type, TypeSig},
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place},
};

const MIN_COLD_OPS: usize = 4;
const MAX_LIVE_INS: usize = 6;

#[derive(Debug, Default)]
pub struct ColdOutlinePass;

impl Pass for ColdOutlinePass {
    fn name(&self) -> &'static str {
        "cold-outline"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let funcs: Vec<OpId> = {
            let m = cx.module();
            let func_name = m.intern_string("func.func");
            ops_under(m, target)
                .into_iter()
                .filter(|&op| {
                    let d = m.op(op);
                    d.name == func_name
                        && d.sym_name.is_valid()
                        && !d.regions.is_empty()
                        && !has_attr(ctx, m, op, "cold")
                        && !has_attr(ctx, m, op, "noinline")
                        && !has_attr(ctx, m, op, "generics")
                })
                .collect()
        };

        let mut next_id = next_cold_trap_index(cx.module());
        let mut ed = cx.edit()?;
        let mut outlined = 0u64;
        for fop in funcs {
            outlined += outline_in_func(&mut ed, ctx, fop, &mut next_id);
        }
        drop(ed);
        cx.stat("cold-blocks-outlined", outlined);
        Ok(())
    }
}

fn has_attr(ctx: &Context, module: &Module, op: OpId, key: &str) -> bool {
    let key_id = module.attr_key(key);
    match ctx.get_attr(module.op(op).attrs) {
        Some(AttrValue::Dict(items, _)) => items.iter().any(|(k, _)| *k == key_id),
        _ => false,
    }
}

fn next_cold_trap_index(module: &Module) -> usize {
    let mut max_n = 0usize;
    for (_, op) in module.ops.iter() {
        if op.sym_name.is_valid()
            && let Some(rest) = module.get_ident(op.sym_name).strip_prefix("cold_trap_")
            && let Ok(n) = rest.parse::<usize>()
        {
            max_n = max_n.max(n + 1);
        }
    }
    max_n
}

fn is_outlineable_type(ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Generic(_)) | None => false,
        _ => true,
    }
}

struct ColdCandidate {
    block: BlockId,
    ops: Vec<OpId>,
    live_ins: Vec<ValueId>,
    live_in_tys: Vec<TypeId>,
}

fn find_candidates(ctx: &Context, module: &Module, fop: OpId) -> Vec<ColdCandidate> {
    let Some(&reg) = module.op(fop).regions.first() else {
        return Vec::new();
    };
    if !matches!(
        module.region(reg).kind,
        RegionKind::SsaCfg | RegionKind::Callable
    ) {
        return Vec::new();
    }
    let blocks = &module.region(reg).blocks;
    if blocks.len() < 2 {
        return Vec::new();
    }

    // Only consider blocks reached exclusively by conditional branches (or switches),
    // never the entry block.
    let mut non_cond_target: AHashSet<BlockId> = AHashSet::new();
    let mut cond_target: AHashSet<BlockId> = AHashSet::new();
    for &b in blocks {
        let tail = module.block_tail(b);
        if !tail.is_valid() {
            continue;
        }
        let d = module.op(tail);
        let tname = module.get_string(d.name);
        let is_cond = matches!(tname, "cf.cond_br" | "cf.switch");
        for s in &d.successors {
            if is_cond {
                cond_target.insert(s.block);
            } else {
                non_cond_target.insert(s.block);
            }
        }
    }

    let mut out = Vec::new();
    for &b in blocks.iter().skip(1) {
        if !cond_target.contains(&b) || non_cond_target.contains(&b) {
            continue;
        }
        let tail = module.block_tail(b);
        if !tail.is_valid() {
            continue;
        }
        let tname = module.get_string(module.op(tail).name);
        if !matches!(tname, "cf.panic" | "llvm.unreachable") {
            continue;
        }
        let ops: Vec<OpId> = module.block_ops(b).collect();
        // Need enough work to justify a call + unreachable stub.
        if ops.len() < MIN_COLD_OPS {
            continue;
        }
        // Skip blocks with nested regions or any op with successors.
        if ops
            .iter()
            .any(|&o| !module.op(o).regions.is_empty() || !module.op(o).successors.is_empty())
        {
            continue;
        }
        // Skip if already an outlined stub (`func.call @__cold_trap_*` + `llvm.unreachable`).
        if ops.len() == 2 && module.get_string(module.op(ops[0]).name) == "func.call" {
            continue;
        }

        // Collect values defined inside `b` (op results only; block args of `b` count as live-ins).
        let mut defined_in_b: AHashSet<ValueId> = AHashSet::new();
        for &o in &ops {
            for &(v, _) in &module.op(o).results {
                defined_in_b.insert(v);
            }
        }

        // Collect unique live-in values in deterministic use order.
        let mut live_ins: Vec<ValueId> = Vec::new();
        let mut live_seen: AHashSet<ValueId> = AHashSet::new();
        let mut bad_type = false;
        for &o in &ops {
            for u in &module.op(o).operands {
                if !defined_in_b.contains(&u.value) && live_seen.insert(u.value) {
                    let ty = module.value(u.value).ty;
                    if !is_outlineable_type(ctx, ty) {
                        bad_type = true;
                        break;
                    }
                    live_ins.push(u.value);
                }
            }
            if bad_type {
                break;
            }
        }
        if bad_type || live_ins.len() > MAX_LIVE_INS {
            continue;
        }
        let live_in_tys: Vec<TypeId> = live_ins.iter().map(|&v| module.value(v).ty).collect();
        out.push(ColdCandidate {
            block: b,
            ops,
            live_ins,
            live_in_tys,
        });
    }
    out
}

fn outline_in_func(
    ed: &mut Editor<'_>,
    ctx: &Context,
    fop: OpId,
    next_id: &mut usize,
) -> u64 {
    let candidates = find_candidates(ctx, ed.module(), fop);
    if candidates.is_empty() {
        return 0;
    }

    let mod_block = ed.module().module_block();
    let mut outlined = 0u64;
    for cand in candidates {
        let helper_name = format!("cold_trap_{}", *next_id);
        *next_id += 1;

        let fn_ty = ctx.intern_type(Type::Func(TypeSig {
            inputs: SmallVec::from_slice(&cand.live_in_tys),
            outputs: SmallVec::new(),
        }));
        let vis_str = ed.module().intern_string("private");
        let vis_attr = ctx.intern_attr(AttrValue::Str(vis_str, TokenSpanIndex::INVALID));
        let fn_ty_attr = ctx.intern_attr(AttrValue::Type(fn_ty, TokenSpanIndex::INVALID));
        let unit_attr = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));

        // 1. Create `func.func private @__cold_trap_N(...) attributes {cold, noinline}` at module end.
        let helper_op = ed.create_op_at(
            ctx,
            Place::End(mod_block),
            "func.func",
            &[],
            &[],
            &[
                ("sym_visibility", vis_attr),
                ("function_type", fn_ty_attr),
                ("cold", unit_attr),
                ("noinline", unit_attr),
            ],
            &[],
        );
        let helper_sym = ed.set_sym_name(ctx, helper_op, &helper_name);
        let (helper_reg, helper_blk) =
            ed.create_region(helper_op, RegionKind::SsaCfg, &cand.live_in_tys);
        let helper_args: Vec<ValueId> = ed.module().block(helper_blk).args.to_vec();
        let params: Vec<Param> = helper_args
            .iter()
            .zip(&cand.live_in_tys)
            .map(|(&value, &ty)| Param {
                value,
                value_span: TokenSpanIndex::INVALID,
                ty,
                ty_span: TokenSpanIndex::INVALID,
                attrs: crate::parser::ir::ids::AttrId::INVALID,
            })
            .collect();
        ed.set_region_params(helper_reg, params);

        // 2. Move all ops of `cand.block` into `helper_blk`, using a temporary anchor op.
        let anchor = ed.create_op_at(
            ctx,
            Place::End(helper_blk),
            "llvm.unreachable",
            &[],
            &[],
            &[],
            &[],
        );
        for &op in &cand.ops {
            ed.move_before(op, anchor);
        }
        ed.erase_op(anchor);

        // 3. Remap every live-in operand inside the moved ops to the corresponding helper arg.
        let remap: AHashMap<ValueId, ValueId> = cand
            .live_ins
            .iter()
            .copied()
            .zip(helper_args.iter().copied())
            .collect();
        for &op in &cand.ops {
            let cur_ops: Vec<ValueId> = ed
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let mut changed = false;
            let new_ops: Vec<ValueId> = cur_ops
                .into_iter()
                .map(|v| match remap.get(&v) {
                    Some(&nv) => {
                        changed = true;
                        nv
                    }
                    None => v,
                })
                .collect();
            if changed {
                ed.set_operands(op, &new_ops);
            }
        }

        // 4. Emit `func.call @__cold_trap_N(%live_ins...)` + `llvm.unreachable` in `cand.block`.
        let callee_attr = ctx.intern_attr(AttrValue::SymbolRef(
            SmallVec::from_slice(&[helper_sym]),
            TokenSpanIndex::INVALID,
        ));
        let _call = ed.create_op_at(
            ctx,
            Place::End(cand.block),
            "func.call",
            &cand.live_ins,
            &[],
            &[("callee", callee_attr)],
            &[],
        );
        let _unreach = ed.create_op_at(
            ctx,
            Place::End(cand.block),
            "llvm.unreachable",
            &[],
            &[],
            &[],
            &[],
        );
        // Ensure `helper_op` carries SYMBOL & ISOLATED_FROM_ABOVE flags (already set by dialect).
        debug_assert!(
            ed.module()
                .op(helper_op)
                .flags
                .contains(OpFlags::ISOLATED_FROM_ABOVE)
        );
        outlined += 1;
    }
    outlined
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

    fn run_pipeline(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "parse failed: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("valid pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    #[test]
    fn outlines_cold_panic_block_with_live_ins() {
        let src = r#"
func.func private @report_trap(i64) attributes {cold}

func.func @checked_add(%a: i64, %b: i64) -> i64 {
  %c0 = arith.constant 0 : i64
  %bad = arith.cmpi slt, %a, %c0 : i64
  cf.cond_br %bad, ^trap, ^ok
^trap:
  %c1 = arith.constant 1 : i64
  %s1 = arith.addi %a, %c1 : i64
  %s2 = arith.addi %s1, %b : i64
  func.call @report_trap(%s2) : (i64) -> ()
  llvm.unreachable
^ok:
  %res = arith.addi %a, %b : i64
  func.return %res : i64
}
"#;
        let out = run_pipeline(src, "cold-outline, verify-structure, verify-types");
        assert!(out.contains("func.func private @cold_trap_0("), "{out}");
        assert!(out.contains("cold"), "{out}");
        assert!(out.contains("noinline"), "{out}");
        assert!(out.contains("func.call @cold_trap_0(%a, %b)"), "{out}");
        assert!(out.contains("llvm.unreachable"), "{out}");
    }

    #[test]
    fn does_not_reoutline_already_cold_function() {
        let src = r#"
func.func private @err_helper(%a: i64) attributes {cold} {
  %c0 = arith.constant 0 : i64
  %bad = arith.cmpi slt, %a, %c0 : i64
  cf.cond_br %bad, ^trap, ^ok
^trap:
  %c1 = arith.constant 1 : i64
  %s1 = arith.addi %a, %c1 : i64
  %s2 = arith.addi %s1, %c1 : i64
  cf.panic "bad"
^ok:
  func.return
}
"#;
        let out = run_pipeline(src, "cold-outline, verify-structure, verify-types");
        assert!(!out.contains("cold_trap_"), "{out}");
    }
}
