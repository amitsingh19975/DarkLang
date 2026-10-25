//! The flat register-bytecode form (`VmFunction`) and the backend that lowers
//! SSA `vm.*` IR into it — out-of-SSA, register allocation, linearization.
//!
//! The tier-0 interpreter runs a `VmFunction` directly; the ORC/JIT path emits it
//! to LLVM (slots → allocas, mem2reg rebuilds SSA). See `vm-runtime-design`.

pub mod attach;
pub mod function;
pub mod insn;
pub mod lower;
pub mod regalloc;

pub use attach::lower_and_attach;
pub use function::{VmFunction, VmParam, VmProgram};
pub use insn::{ConstVal, InsnOp, Pc, Slot, VmFnId, VmInsn};
pub use lower::lower_function;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::old_parser::passes::lower_to_vm;
    use crate::old_parser::rewrite::callgraph::top_level_functions;
    use crate::testing::compile;
    use dark_lang_common::index::Index;

    /// Lower the named function (after running the in-place `lower_to_vm` so its
    /// body is `vm.*`).
    fn lower_named(src: &str, fn_name: &str) -> VmFunction {
        let mut r = compile(src).expect("parse ok");
        let ctx = r.ctx.clone();
        lower_to_vm(&mut r.module, &ctx);
        let op = top_level_functions(&r.module)
            .into_iter()
            .find(|(_, n)| r.module.get_ident(*n) == fn_name)
            .map(|(op, _)| op)
            .expect("function present");
        lower_function(&r.module, &ctx, op)
    }

    #[test]
    fn straight_line() {
        let f = lower_named(
            r#"
            #const func.def @c(%a : !i32, %b : !i32) -> !i32 {
                ^entry:
                    %s = arith.addi %a, %b : !i32;
                    %d = arith.muli %s, %a : !i32;
                    ctrl.ret %d : !i32;
            }
            "#,
            "c",
        );
        // params %a=s0,%b=s1; %s=s2; %d reuses %b's dead slot s1 (Stage B reuse).
        assert_eq!(f.num_slots, 3, "4 values, 3 slots after reuse:\n{f}");
        assert_eq!(
            f.params.iter().map(|p| p.slot).collect::<Vec<_>>(),
            vec![Slot(0), Slot(1)]
        );
        // addi s2 = s0,s1 ; muli s1 = s2,s0 ; ret s1
        assert_eq!(f.code.len(), 3, "{f}");
        assert!(matches!(
            f.code[0].op,
            InsnOp::Vm(crate::old_parser::ops::vm::VmOp::AddI)
        ));
        assert_eq!(f.code[0].dst, Some(Slot(2)));
        assert_eq!(&f.code[0].srcs[..], &[Slot(0), Slot(1)]);
        assert!(matches!(
            f.code[2].op,
            InsnOp::Vm(crate::old_parser::ops::vm::VmOp::Ret)
        ));
        // %d == muli's dst == ret's src (same slot).
        assert_eq!(f.code[2].srcs.first().copied(), f.code[1].dst);
    }

    #[test]
    fn dump_shows_bytecode_after_replace() {
        use crate::old_parser::ir::dumper::IrModuleDisplay;
        let mut r = compile(
            r#"
            #const func.def @c(%a : !i32, %b : !i32) -> !i32 {
                ^entry:
                    %s = arith.addi %a, %b : !i32;
                    ctrl.ret %s : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        lower_to_vm(&mut r.module, &ctx);
        let op = top_level_functions(&r.module)
            .into_iter()
            .find(|(_, n)| r.module.get_ident(*n) == "c")
            .map(|(op, _)| op)
            .unwrap();
        lower_and_attach(&mut r.module, &ctx, op);

        let dump = |show_vm: bool| {
            format!(
                "{}",
                IrModuleDisplay {
                    module: &r.module,
                    ctx: &ctx,
                    show_types: false,
                    show_vm_bytecode: show_vm,
                }
            )
        };
        // Flag on → register disassembly (slots + legend, no blocks).
        let vm = dump(true);
        assert!(vm.contains("func.def @c"), "header present:\n{vm}");
        assert!(vm.contains("; params: %a=s0 %b=s1"), "param legend:\n{vm}");
        assert!(vm.contains("vm.addi s0, s1"), "slot-form bytecode:\n{vm}");
        assert!(!vm.contains("^entry"), "blocks hidden:\n{vm}");
        // Flag off (default) → SSA body (%-names + blocks), round-trippable.
        let ssa = dump(false);
        assert!(ssa.contains("^entry"), "blocks shown by default:\n{ssa}");
        assert!(ssa.contains("vm.addi %a, %b"), "SSA operand form:\n{ssa}");
        assert!(!ssa.contains("; params:"), "no legend without flag:\n{ssa}");
    }

    #[test]
    fn per_func_attr_enables_bytecode() {
        use crate::old_parser::ir::dumper::IrModuleDisplay;
        // `#{ show_vm_bytecode }` on the func forces its disasm even with the
        // global flag off.
        let mut r = compile(
            r#"
            #const func.def @c(%a : !i32) -> !i32 #{ show_vm_bytecode } {
                ^entry:
                    ctrl.ret %a : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        lower_to_vm(&mut r.module, &ctx);
        let op = top_level_functions(&r.module)
            .into_iter()
            .find(|(_, n)| r.module.get_ident(*n) == "c")
            .map(|(op, _)| op)
            .unwrap();
        lower_and_attach(&mut r.module, &ctx, op);

        // Global flag OFF, but the attr opts this fn in → bytecode shown.
        let dump = format!(
            "{}",
            IrModuleDisplay {
                module: &r.module,
                ctx: &ctx,
                show_types: false,
                show_vm_bytecode: false,
            }
        );
        assert!(
            dump.contains("; params: %a=s0"),
            "attr enabled disasm:\n{dump}"
        );
        assert!(dump.contains("vm.ret s0"), "bytecode via attr:\n{dump}");
        assert!(!dump.contains("^entry"), "SSA hidden:\n{dump}");
    }

    #[test]
    fn single_pred_block_arg_coalesces() {
        // One predecessor passing %a to ^next(%x) → %x coalesces with %a, the
        // edge move vanishes entirely.
        let f = lower_named(
            r#"
            #const func.def @g(%a : !i32) -> !i32 {
                ^entry:
                    ctrl.br ^next(%a);
                ^next(%x : !i32):
                    ctrl.ret %x : !i32;
            }
            "#,
            "g",
        );
        assert_eq!(
            f.code
                .iter()
                .filter(|i| matches!(i.op, InsnOp::Move))
                .count(),
            0,
            "move coalesced away:\n{f}"
        );
        assert_eq!(f.num_slots, 1, "%a and %x share one slot:\n{f}");
    }

    #[test]
    fn slots_reused_after_death() {
        // Each value dies right after the next is defined → linear-scan recycles.
        let f = lower_named(
            r#"
            #const func.def @r(%a : !i32) -> !i32 {
                ^entry:
                    %b = arith.addi %a, %a : !i32;
                    %c = arith.muli %b, %b : !i32;
                    %d = arith.subi %c, %c : !i32;
                    ctrl.ret %d : !i32;
            }
            "#,
            "r",
        );
        // 4 SSA values (%a,%b,%c,%d), but max 2 live at once → 2 slots.
        assert_eq!(f.num_slots, 2, "reuse to 2 slots:\n{f}");
    }

    #[test]
    fn branch_with_block_args_becomes_moves() {
        // cond_br to two arg-less blocks; each returns. Then ^j is reached via
        // br with a block arg → edge move.
        let f = lower_named(
            r#"
            #const func.def @f(%c : !bool, %a : !i32, %b : !i32) -> !i32 {
                ^entry:
                    ctrl.cond_br %c, ^t, ^e;
                ^t:
                    ctrl.br ^j(%a);
                ^e:
                    ctrl.br ^j(%b);
                ^j(%x : !i32):
                    ctrl.ret %x : !i32;
            }
            "#,
            "f",
        );
        // ^j(%x) coalesces with one incoming (say %a) → that move drops; the
        // other incoming (%b) interferes with %a at entry, so its move stays.
        let n_moves = f
            .code
            .iter()
            .filter(|i| matches!(i.op, InsnOp::Move))
            .count();
        assert_eq!(n_moves, 1, "one move survives after coalescing:\n{f}");
        // cond_br present, with a resolved target.
        let cbr = f
            .code
            .iter()
            .find(|i| matches!(i.op, InsnOp::Vm(crate::old_parser::ops::vm::VmOp::CondBr)))
            .expect("cond_br");
        assert!(cbr.target.is_some(), "cond_br target resolved:\n{f}");
        // A `vm.ret` exists.
        assert!(
            f.code
                .iter()
                .any(|i| matches!(i.op, InsnOp::Vm(crate::old_parser::ops::vm::VmOp::Ret)))
        );
    }
}
