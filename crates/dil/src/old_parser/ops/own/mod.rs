use crate::old_parser::{
    ir::{block::Op, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OwnOp {
    Alloca,
    Move,
    Copy,
    Borrow,
    BorrowMut,
    Reborrow,
    EndBorrow,
    Drop,
    Consume,
}

impl OwnOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "own.alloca" => Self::Alloca,
            "own.move" => Self::Move,
            "own.copy" => Self::Copy,
            "own.borrow" => Self::Borrow,
            "own.borrow.mut" => Self::BorrowMut,
            "own.reborrow" => Self::Reborrow,
            "own.end.borrow" => Self::EndBorrow,
            "own.drop" => Self::Drop,
            "own.consume" => Self::Consume,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Alloca => "own.alloca",
            Self::Move => "own.move",
            Self::Copy => "own.copy",
            Self::Borrow => "own.borrow",
            Self::BorrowMut => "own.borrow.mut",
            Self::Reborrow => "own.reborrow",
            Self::EndBorrow => "own.end.borrow",
            Self::Drop => "own.drop",
            Self::Consume => "own.consume",
        }
    }
}

/// Is `own.alloca`'s size statically known? Its size is the first operand — a
/// literal, or an SSA value defined by a `const` op. Known → stack (`vm.alloca`),
/// unknown/dynamic → heap (`vm.alloc`).
fn alloca_size_is_known(op: &Op, module: &IrModule) -> bool {
    use crate::old_parser::ir::operand::IrOperand;
    use crate::old_parser::ir::value::ValueDef;
    match op.operands.first() {
        Some(IrOperand::IntLit { .. }) => true,
        Some(IrOperand::Ssa(v)) => match module.value(*v).def {
            ValueDef::OpResult { op: def, .. } => {
                matches!(
                    module.get_string(module.op(def).op_name),
                    "arith.const" | "vm.const"
                )
            }
            _ => false,
        },
        _ => false,
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OwnDialect;

impl IrDialect for OwnDialect {
    fn name(&self) -> &'static str {
        "own"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("own.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            OwnOp::Alloca.as_str(),
            OwnOp::Move.as_str(),
            OwnOp::Copy.as_str(),
            OwnOp::Borrow.as_str(),
            OwnOp::BorrowMut.as_str(),
            OwnOp::Reborrow.as_str(),
            OwnOp::EndBorrow.as_str(),
            OwnOp::Drop.as_str(),
            OwnOp::Consume.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::old_parser::op::ParseContext) -> bool {
        OwnOp::parse(name).is_some()
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    /// Comptime lowering: `own.* → vm.*` (the vm 0x800 range mirrors the `own`
    /// dialect). The interp executes these against the generational descriptors
    /// (ownership / use-after-free / bounds tracking). `own.alloca` lowers to
    /// `vm.alloca` (stack, frame-scoped) when its size is statically known,
    /// otherwise `vm.alloc` (heap, block allocator).
    fn to_vm(
        &self,
        op: &Op,
        module: &IrModule,
        _ctx: &Context,
    ) -> Option<crate::old_parser::ops::vm::VmOp> {
        use crate::old_parser::ops::vm::VmOp;
        Some(match OwnOp::parse(module.get_string(op.op_name))? {
            OwnOp::Alloca => {
                if alloca_size_is_known(op, module) {
                    VmOp::Alloca
                } else {
                    VmOp::Alloc
                }
            }
            OwnOp::Move => VmOp::Move,
            OwnOp::Copy => VmOp::Copy,
            OwnOp::Borrow => VmOp::Borrow,
            OwnOp::BorrowMut => VmOp::BorrowMut,
            OwnOp::Reborrow => VmOp::Reborrow,
            OwnOp::EndBorrow => VmOp::EndBorrow,
            OwnOp::Drop => VmOp::Drop,
            OwnOp::Consume => VmOp::Consume,
        })
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        let _ = OwnOp::parse(Writer::string(module, op.op_name));
        writer.write_generic_op(ctx, module, op)
    }
}
