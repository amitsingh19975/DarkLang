use std::fmt;

use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::{
    emitter::Emitter,
    errors::diganostic_error::{ReturnArityMismatch, ReturnTypeMismatch},
};

use crate::old_parser::{
    ir::{
        block::Op, context::Context, func::FuncInfo, ids::TypeId, module::IrModule,
        operand::IrOperand,
    },
    op::OpFlags,
    pass::{
        analysis::AnalysisManager, anchor::OpAnchor, context::PassContext, op_ref::OpRefMut,
        pass::Pass, preservation::AnalysisPreservation, result::PassResult,
    },
};

/// Verifies that every `ctrl.ret` operand type matches the function's return type.
///
/// Emits E057 on type mismatch and E058 on arity mismatch.
pub struct VerifyReturnsPass;

impl Pass for VerifyReturnsPass {
    fn name(&self) -> &'static str {
        "verify-returns"
    }

    fn anchor(&self) -> OpAnchor {
        OpAnchor::Function
    }

    fn run(
        &mut self,
        op: OpRefMut<'_>,
        _am: &mut AnalysisManager,
        ctx: &mut PassContext,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> PassResult {
        let module = op.module();
        let func = op.func();
        let mut failed = false;

        let body = func.body;
        if body.is_valid() {
            for &bid in module.region(body).blocks.iter() {
                for oid in module.block_ops(bid) {
                    let ir_op = module.op(oid);
                    // Any return terminator (dialect-agnostic), not just `ctrl.ret`.
                    if !ir_op.flags.contains(OpFlags::IS_RETURN) {
                        continue;
                    }
                    if !check_ret(ir_op, func, module, &ctx.ir_ctx, emitter) {
                        failed = true;
                    }
                }
            }
        }

        if failed {
            PassResult::Failure
        } else {
            PassResult::Success
        }
    }

    fn preserved_analyses(&self) -> AnalysisPreservation {
        AnalysisPreservation::all()
    }
}

fn check_ret(
    op: &Op,
    func: &FuncInfo,
    module: &IrModule,
    ctx: &Context,
    emitter: &Emitter<'_, TokenIndex>,
) -> bool {
    let ssa_operands: Vec<&IrOperand> = op
        .operands
        .iter()
        .filter(|o| matches!(o, IrOperand::Ssa(_)))
        .collect();

    let expected_count = func.ret_ty.len();
    let got_count = ssa_operands.len();

    // Arity check: ctrl.ret carries at most one SSA operand.
    // ret_ty empty ↔ no operand; ret_ty one ↔ one operand.
    if got_count != expected_count {
        let pos = if op.src_token.is_valid() {
            module.get_token_span(op.src_token).start_index()
        } else {
            TokenIndex::INVALID
        };
        emitter
            .error(pos, ReturnArityMismatch::message(got_count, expected_count))
            .code(ReturnArityMismatch::CODE)
            .emit()
            .ok();
        return false;
    }

    // Type check each operand against the parallel ret_ty entry.
    let mut ok = true;
    for (i, operand) in ssa_operands.iter().enumerate() {
        let IrOperand::Ssa(val_id) = operand else {
            continue;
        };
        let val = module.value(*val_id);
        let actual_ty = val.ty;
        let expected_ty = func.ret_ty[i];

        // Skip values whose type hasn't been resolved yet — type inference hasn't run.
        if !actual_ty.is_valid() || !expected_ty.is_valid() {
            continue;
        }

        if actual_ty == expected_ty {
            continue;
        }

        // Dependent return: a `!type` value used in type position (`-> %t`) is a
        // `TypeParam`, whose concrete type is known only after monomorphization
        // evaluates the comptime value. Defer — like `is_param_vs_concrete` for
        // input types. (Two equal params already passed the `==` check above.)
        if is_dependent(ctx, actual_ty) || is_dependent(ctx, expected_ty) {
            continue;
        }

        // Find a reasonable source position: prefer the operand span, fall back to the op.
        let span_idx = op
            .operand_spans
            .get(
                op.operands
                    .iter()
                    .position(|o| matches!(o, IrOperand::Ssa(v) if v == val_id))
                    .unwrap_or(0),
            )
            .copied()
            .filter(|t| t.is_valid())
            .unwrap_or(op.src_token);
        let span = if span_idx.is_valid() {
            module.get_token_span(span_idx).start_index()
        } else {
            TokenIndex::INVALID
        };
        // Marker covers the returned value `%name` (sigil + name).
        let marker_len = module.get_ident(val.name).chars().count() + 1;

        let found_str = format_type(ctx, module, actual_ty);
        let expected_str = format_type(ctx, module, expected_ty);

        emitter
            .error(span, ReturnTypeMismatch::message(&found_str, &expected_str))
            .code(ReturnTypeMismatch::CODE)
            .set_primary_marker_len(marker_len)
            .emit()
            .ok();
        ok = false;
    }

    ok
}

/// A type that involves an unresolved `TypeParam` (dependent on a `!type` value),
/// resolved only at monomorphization. Checked one level into composites.
fn is_dependent(ctx: &Context, id: TypeId) -> bool {
    use crate::old_parser::ir::types::{IrType, IrTypeArg};
    match ctx.get_type(id) {
        Some(IrType::TypeParam(_)) => true,
        Some(IrType::Ptr(inner)) => is_dependent(ctx, *inner),
        Some(IrType::Tuple(elems)) => elems.iter().any(|&e| is_dependent(ctx, e)),
        Some(IrType::Generic(_, args)) => args.iter().any(|a| match a {
            IrTypeArg::Type(t) => is_dependent(ctx, *t),
            IrTypeArg::Attr(_) => false,
        }),
        _ => false,
    }
}

/// Format a `TypeId` as the canonical IR text (e.g. `!i32`, `!ptr<!i32>`).
fn format_type(ctx: &Context, module: &IrModule, id: TypeId) -> String {
    struct TypeDisplay<'a> {
        ctx: &'a Context,
        module: &'a IrModule,
        id: TypeId,
    }
    impl fmt::Display for TypeDisplay<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "!")?;
            match self.ctx.get_type(self.id) {
                None => write!(f, "<invalid>"),
                Some(ty) => write_type_inner(f, self.ctx, self.module, ty),
            }
        }
    }
    format!("{}", TypeDisplay { ctx, module, id })
}

fn write_type_inner(
    f: &mut fmt::Formatter<'_>,
    ctx: &Context,
    module: &IrModule,
    ty: &crate::old_parser::ir::types::IrType,
) -> fmt::Result {
    use crate::old_parser::ir::types::{IrType, IrTypeArg};
    match ty {
        IrType::Unit => write!(f, "unit"),
        IrType::Bool => write!(f, "bool"),
        IrType::Never => write!(f, "never"),
        IrType::TypeVal => write!(f, "type"),
        IrType::Index => write!(f, "index"),
        IrType::None => write!(f, "none"),
        IrType::Integer(bits) => write!(f, "i{bits}"),
        IrType::Float(fk) => {
            use crate::old_parser::ir::types::FloatKind;
            let s = match fk {
                FloatKind::F16 => "f16",
                FloatKind::BF16 => "bf16",
                FloatKind::F32 => "f32",
                FloatKind::F64 => "f64",
                FloatKind::F80 => "f80",
                FloatKind::F128 => "f128",
                FloatKind::PpcF128 => "ppc_f128",
            };
            write!(f, "{s}")
        }
        IrType::Ptr(inner) => {
            write!(f, "ptr<")?;
            write_type_ref(f, ctx, module, *inner)?;
            write!(f, ">")
        }
        IrType::Tuple(elems) => {
            write!(f, "tuple<")?;
            for (i, &e) in elems.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write_type_ref(f, ctx, module, e)?;
            }
            write!(f, ">")
        }
        IrType::Named(id) => write!(f, "{}", module.get_ident(*id)),
        IrType::Generic(name, args) => {
            write!(f, "{}", module.get_ident(*name))?;
            if !args.is_empty() {
                write!(f, "<")?;
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    match arg {
                        IrTypeArg::Type(tid) => write_type_ref(f, ctx, module, *tid)?,
                        IrTypeArg::Attr(_) => write!(f, "#<attr>")?,
                    }
                }
                write!(f, ">")?;
            }
            Ok(())
        }
        IrType::Pending => write!(f, "<pending>"),
        IrType::Poison => write!(f, "<poison>"),
        // For complex types, fall back to a simple label.
        _ => write!(f, "<type>"),
    }
}

fn write_type_ref(
    f: &mut fmt::Formatter<'_>,
    ctx: &Context,
    module: &IrModule,
    id: TypeId,
) -> fmt::Result {
    write!(f, "!")?;
    match ctx.get_type(id) {
        None => write!(f, "<invalid>"),
        Some(ty) => write_type_inner(f, ctx, module, ty),
    }
}
