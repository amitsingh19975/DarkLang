use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::emitter::Emitter;
use smallvec::smallvec;

use crate::old_parser::{
    ir::{
        attr::{IrAttrKey, IrAttrValue},
        block::Op,
        context::Context,
        dumper::Writer,
        ids::TypeId,
        module::IrModule,
        types::IrType,
    },
    op::{InferResult, IrDialect, IrTypeInfer, MatchRule, OpFlags, ParseContext},
};

pub mod cst_parser;
pub mod ir;

// == Op enum

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArithOp {
    // Const
    Const,
    // Generic arithmetic (binary) — polymorphic over numeric T (no i/f suffix).
    // Result type = operand type; resolved to the concrete op (addi/addf/…) at
    // monomorphization once T is known. Used in generic/`!type`-param bodies.
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Max,
    Min,
    Neg, // generic unary negation
    // Integer arithmetic (binary)
    Addi,
    Subi,
    Muli,
    Divui,
    Divsi,
    Remui,
    Remsi,
    Ceildivsi,
    Ceildivui,
    Floordivsi,
    MuliExtended,
    MulsiExtended,
    AdduiExtended,
    // Integer bitwise (binary)
    Andi,
    Ori,
    Xori,
    Shli,
    Shrui,
    Shrsi,
    // Integer comparison
    CmpI,
    // Integer min/max (binary)
    Maxsi,
    Maxui,
    Minsi,
    Minui,
    // Float arithmetic (binary)
    Addf,
    Subf,
    Mulf,
    Divf,
    Remf,
    Maximumf,
    Minimumf,
    Maxnumf,
    Minnumf,
    // Float unary
    Negf,
    // Float comparison
    CmpF,
    // Casts
    Extsi,
    Extui,
    Extf,
    Truncf,
    Trunci,
    Sitofp,
    Uitofp,
    Fptosi,
    Fptoui,
    Bitcast,
    IndexCast,
    IndexCastui,
    ScalingExtf,
    ScalingTruncf,
    // Misc
    Select,
}

impl ArithOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "arith.const" => Self::Const,
            "arith.add" => Self::Add,
            "arith.sub" => Self::Sub,
            "arith.mul" => Self::Mul,
            "arith.div" => Self::Div,
            "arith.rem" => Self::Rem,
            "arith.max" => Self::Max,
            "arith.min" => Self::Min,
            "arith.neg" => Self::Neg,
            "arith.addi" => Self::Addi,
            "arith.subi" => Self::Subi,
            "arith.muli" => Self::Muli,
            "arith.divui" => Self::Divui,
            "arith.divsi" => Self::Divsi,
            "arith.remui" => Self::Remui,
            "arith.remsi" => Self::Remsi,
            "arith.ceildivsi" => Self::Ceildivsi,
            "arith.ceildivui" => Self::Ceildivui,
            "arith.floordivsi" => Self::Floordivsi,
            "arith.muli_extended" => Self::MuliExtended,
            "arith.mulsi_extended" => Self::MulsiExtended,
            "arith.addui_extended" => Self::AdduiExtended,
            "arith.andi" => Self::Andi,
            "arith.ori" => Self::Ori,
            "arith.xori" => Self::Xori,
            "arith.shli" => Self::Shli,
            "arith.shrui" => Self::Shrui,
            "arith.shrsi" => Self::Shrsi,
            "arith.cmpi" => Self::CmpI,
            "arith.maxsi" => Self::Maxsi,
            "arith.maxui" => Self::Maxui,
            "arith.minsi" => Self::Minsi,
            "arith.minui" => Self::Minui,
            "arith.addf" => Self::Addf,
            "arith.subf" => Self::Subf,
            "arith.mulf" => Self::Mulf,
            "arith.divf" => Self::Divf,
            "arith.remf" => Self::Remf,
            "arith.negf" => Self::Negf,
            "arith.maximumf" => Self::Maximumf,
            "arith.minimumf" => Self::Minimumf,
            "arith.maxnumf" => Self::Maxnumf,
            "arith.minnumf" => Self::Minnumf,
            "arith.cmpf" => Self::CmpF,
            "arith.extsi" => Self::Extsi,
            "arith.extui" => Self::Extui,
            "arith.extf" => Self::Extf,
            "arith.truncf" => Self::Truncf,
            "arith.trunci" => Self::Trunci,
            "arith.sitofp" => Self::Sitofp,
            "arith.uitofp" => Self::Uitofp,
            "arith.fptosi" => Self::Fptosi,
            "arith.fptoui" => Self::Fptoui,
            "arith.bitcast" => Self::Bitcast,
            "arith.index_cast" => Self::IndexCast,
            "arith.index_castui" => Self::IndexCastui,
            "arith.scaling_extf" => Self::ScalingExtf,
            "arith.scaling_truncf" => Self::ScalingTruncf,
            "arith.select" => Self::Select,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Const => "arith.const",
            Self::Add => "arith.add",
            Self::Sub => "arith.sub",
            Self::Mul => "arith.mul",
            Self::Div => "arith.div",
            Self::Rem => "arith.rem",
            Self::Max => "arith.max",
            Self::Min => "arith.min",
            Self::Neg => "arith.neg",
            Self::Addi => "arith.addi",
            Self::Subi => "arith.subi",
            Self::Muli => "arith.muli",
            Self::Divui => "arith.divui",
            Self::Divsi => "arith.divsi",
            Self::Remui => "arith.remui",
            Self::Remsi => "arith.remsi",
            Self::Ceildivsi => "arith.ceildivsi",
            Self::Ceildivui => "arith.ceildivui",
            Self::Floordivsi => "arith.floordivsi",
            Self::MuliExtended => "arith.muli_extended",
            Self::MulsiExtended => "arith.mulsi_extended",
            Self::AdduiExtended => "arith.addui_extended",
            Self::Andi => "arith.andi",
            Self::Ori => "arith.ori",
            Self::Xori => "arith.xori",
            Self::Shli => "arith.shli",
            Self::Shrui => "arith.shrui",
            Self::Shrsi => "arith.shrsi",
            Self::CmpI => "arith.cmpi",
            Self::Maxsi => "arith.maxsi",
            Self::Maxui => "arith.maxui",
            Self::Minsi => "arith.minsi",
            Self::Minui => "arith.minui",
            Self::Addf => "arith.addf",
            Self::Subf => "arith.subf",
            Self::Mulf => "arith.mulf",
            Self::Divf => "arith.divf",
            Self::Remf => "arith.remf",
            Self::Negf => "arith.negf",
            Self::Maximumf => "arith.maximumf",
            Self::Minimumf => "arith.minimumf",
            Self::Maxnumf => "arith.maxnumf",
            Self::Minnumf => "arith.minnumf",
            Self::CmpF => "arith.cmpf",
            Self::Extsi => "arith.extsi",
            Self::Extui => "arith.extui",
            Self::Extf => "arith.extf",
            Self::Truncf => "arith.truncf",
            Self::Trunci => "arith.trunci",
            Self::Sitofp => "arith.sitofp",
            Self::Uitofp => "arith.uitofp",
            Self::Fptosi => "arith.fptosi",
            Self::Fptoui => "arith.fptoui",
            Self::Bitcast => "arith.bitcast",
            Self::IndexCast => "arith.index_cast",
            Self::IndexCastui => "arith.index_castui",
            Self::ScalingExtf => "arith.scaling_extf",
            Self::ScalingTruncf => "arith.scaling_truncf",
            Self::Select => "arith.select",
        }
    }
}

// == Type inference

/// Arith type-inference hook, parameterised by op kind.
/// Stored as `'static` singletons - zero allocation per call.
struct ArithTypeInfer(ir::ArithOpKind);

// Safety: ArithOpKind is Copy + no interior mutability → Send + Sync.
unsafe impl Send for ArithTypeInfer {}
unsafe impl Sync for ArithTypeInfer {}

static INFER_CONST: ArithTypeInfer = ArithTypeInfer(ir::ArithOpKind::Const);
static INFER_CAST: ArithTypeInfer = ArithTypeInfer(ir::ArithOpKind::Cast);
static INFER_BINARY: ArithTypeInfer = ArithTypeInfer(ir::ArithOpKind::Binary);
static INFER_BINARY_EXT: ArithTypeInfer = ArithTypeInfer(ir::ArithOpKind::BinaryExtended);
static INFER_ADDUI_EXT: ArithTypeInfer = ArithTypeInfer(ir::ArithOpKind::AdduiExtended);
static INFER_UNARY: ArithTypeInfer = ArithTypeInfer(ir::ArithOpKind::Unary);
static INFER_CMPI: ArithTypeInfer = ArithTypeInfer(ir::ArithOpKind::CmpI);
static INFER_CMPF: ArithTypeInfer = ArithTypeInfer(ir::ArithOpKind::CmpF);
static INFER_SELECT: ArithTypeInfer = ArithTypeInfer(ir::ArithOpKind::Select);

impl IrTypeInfer for ArithTypeInfer {
    fn infer(
        &self,
        op: &Op,
        _module: &IrModule,
        operand_types: &[TypeId],
        ctx: &Context,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> InferResult {
        match self.0 {
            // Homogeneous binary ops: result type = operand type.
            ir::ArithOpKind::Binary => {
                let ty = operand_types.first().copied().unwrap_or(TypeId::INVALID);
                if !ty.is_valid() {
                    return InferResult::Deferred;
                }
                InferResult::Inferred(smallvec![ty])
            }

            // Unary ops: result type = operand type.
            ir::ArithOpKind::Unary => {
                let ty = operand_types.first().copied().unwrap_or(TypeId::INVALID);
                if !ty.is_valid() {
                    return InferResult::Deferred;
                }
                InferResult::Inferred(smallvec![ty])
            }

            // Comparison ops: operands must be resolved; result is always !bool.
            ir::ArithOpKind::CmpI | ir::ArithOpKind::CmpF => {
                if operand_types.iter().any(|t| !t.is_valid()) {
                    return InferResult::Deferred;
                }
                let bool_ty = ctx.intern_type(IrType::Bool);
                InferResult::Inferred(smallvec![bool_ty])
            }

            // Select: operands are [cond, a, b]; result type = type of `a`.
            ir::ArithOpKind::Select => {
                let ty = operand_types.get(1).copied().unwrap_or(TypeId::INVALID);
                if !ty.is_valid() {
                    return InferResult::Deferred;
                }
                InferResult::Inferred(smallvec![ty])
            }

            // muli_extended / mulsi_extended: two results, both = operand type.
            ir::ArithOpKind::BinaryExtended => {
                let ty = operand_types.first().copied().unwrap_or(TypeId::INVALID);
                if !ty.is_valid() {
                    return InferResult::Deferred;
                }
                InferResult::Inferred(smallvec![ty, ty])
            }

            // addui_extended: result0 = operand type, result1 = !bool (overflow).
            ir::ArithOpKind::AdduiExtended => {
                let ty = operand_types.first().copied().unwrap_or(TypeId::INVALID);
                if !ty.is_valid() {
                    return InferResult::Deferred;
                }
                let bool_ty = ctx.intern_type(IrType::Bool);
                InferResult::Inferred(smallvec![ty, bool_ty])
            }

            // `arith.const <lit> : !T` — `!T` is the result type. A bare `: !T`
            // sig (no `->`) lands entirely in `inputs`, so read it from there.
            ir::ArithOpKind::Const => {
                let ty = op
                    .type_sig
                    .as_ref()
                    .and_then(|s| s.inputs.first().or_else(|| s.outputs.first()))
                    .copied()
                    .unwrap_or(TypeId::INVALID);
                if !ty.is_valid() {
                    return InferResult::Deferred;
                }
                InferResult::Inferred(smallvec![ty])
            }

            // `arith.extsi %a : !src to !dst` — CastTypeSig stores src in inputs,
            // dst in outputs. Result = dst.
            ir::ArithOpKind::Cast => {
                let ty = op
                    .type_sig
                    .as_ref()
                    .and_then(|s| s.outputs.first())
                    .copied()
                    .unwrap_or(TypeId::INVALID);
                if !ty.is_valid() {
                    return InferResult::Deferred;
                }
                InferResult::Inferred(smallvec![ty])
            }
        }
    }
}

// == Dialect

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ArithDialect;

impl IrDialect for ArithDialect {
    fn name(&self) -> &'static str {
        "arith"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("arith.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            ArithOp::Const.as_str(),
            ArithOp::Add.as_str(),
            ArithOp::Sub.as_str(),
            ArithOp::Mul.as_str(),
            ArithOp::Div.as_str(),
            ArithOp::Rem.as_str(),
            ArithOp::Max.as_str(),
            ArithOp::Min.as_str(),
            ArithOp::Neg.as_str(),
            ArithOp::Addi.as_str(),
            ArithOp::Subi.as_str(),
            ArithOp::Muli.as_str(),
            ArithOp::Divui.as_str(),
            ArithOp::Divsi.as_str(),
            ArithOp::Remui.as_str(),
            ArithOp::Remsi.as_str(),
            ArithOp::Ceildivsi.as_str(),
            ArithOp::Ceildivui.as_str(),
            ArithOp::Floordivsi.as_str(),
            ArithOp::MuliExtended.as_str(),
            ArithOp::MulsiExtended.as_str(),
            ArithOp::AdduiExtended.as_str(),
            ArithOp::Andi.as_str(),
            ArithOp::Ori.as_str(),
            ArithOp::Xori.as_str(),
            ArithOp::Shli.as_str(),
            ArithOp::Shrui.as_str(),
            ArithOp::Shrsi.as_str(),
            ArithOp::CmpI.as_str(),
            ArithOp::Maxsi.as_str(),
            ArithOp::Maxui.as_str(),
            ArithOp::Minsi.as_str(),
            ArithOp::Minui.as_str(),
            ArithOp::Addf.as_str(),
            ArithOp::Subf.as_str(),
            ArithOp::Mulf.as_str(),
            ArithOp::Divf.as_str(),
            ArithOp::Remf.as_str(),
            ArithOp::Negf.as_str(),
            ArithOp::Maximumf.as_str(),
            ArithOp::Minimumf.as_str(),
            ArithOp::Maxnumf.as_str(),
            ArithOp::Minnumf.as_str(),
            ArithOp::CmpF.as_str(),
            ArithOp::Extsi.as_str(),
            ArithOp::Extui.as_str(),
            ArithOp::Extf.as_str(),
            ArithOp::Truncf.as_str(),
            ArithOp::Trunci.as_str(),
            ArithOp::Sitofp.as_str(),
            ArithOp::Uitofp.as_str(),
            ArithOp::Fptosi.as_str(),
            ArithOp::Fptoui.as_str(),
            ArithOp::Bitcast.as_str(),
            ArithOp::IndexCast.as_str(),
            ArithOp::IndexCastui.as_str(),
            ArithOp::ScalingExtf.as_str(),
            ArithOp::ScalingTruncf.as_str(),
            ArithOp::Select.as_str(),
        ];
        OPS
    }

    fn matches(&self, op_name: &str, ctx: ParseContext) -> bool {
        match ctx {
            ParseContext::ModuleItem => false,
            _ => ArithOp::parse(op_name).is_some(),
        }
    }

    fn flags(&self, _name: &str) -> OpFlags {
        OpFlags::PURE
    }

    fn get_cst_parser(&self) -> Option<&dyn crate::old_parser::op::IrCstParser> {
        Some(self)
    }

    fn get_type_infer(&self, op_name: &str) -> Option<&'static dyn IrTypeInfer> {
        match ir::ArithOpKind::classify(op_name) {
            ir::ArithOpKind::Binary => Some(&INFER_BINARY),
            ir::ArithOpKind::BinaryExtended => Some(&INFER_BINARY_EXT),
            ir::ArithOpKind::AdduiExtended => Some(&INFER_ADDUI_EXT),
            ir::ArithOpKind::Unary => Some(&INFER_UNARY),
            ir::ArithOpKind::CmpI => Some(&INFER_CMPI),
            ir::ArithOpKind::CmpF => Some(&INFER_CMPF),
            ir::ArithOpKind::Select => Some(&INFER_SELECT),
            ir::ArithOpKind::Const => Some(&INFER_CONST),
            ir::ArithOpKind::Cast => Some(&INFER_CAST),
        }
    }

    /// Comptime lowering: `arith.* → vm.*` (fixed-width / "fast" ops). Signedness
    /// is encoded in the op name (signless integer types), so it maps 1:1 onto the
    /// sign-split vm opcodes. Bignum dispatch (comptime_int → `vm.*big`) is future
    /// (no comptime_int type yet), so everything maps to the fast variant.
    fn to_vm(
        &self,
        op: &crate::old_parser::ir::block::Op,
        module: &IrModule,
        _ctx: &Context,
    ) -> Option<crate::old_parser::ops::vm::VmOp> {
        use crate::old_parser::ops::vm::VmOp::*;
        let name = module.get_string(op.op_name);
        let s = name.strip_prefix("arith.")?;
        Some(match s {
            "addi" => AddI,
            "subi" => SubI,
            "muli" => MulI,
            "divsi" => DivSI,
            "divui" => DivUI,
            "remsi" => RemSI,
            "remui" => RemUI,
            "andi" => AndI,
            "ori" => OrI,
            "xori" => XorI,
            "shli" => ShlI,
            "shrui" => ShrLI,
            "shrsi" => ShrAI,
            "ceildivsi" => CeilDivSI,
            "ceildivui" => CeilDivUI,
            "floordivsi" => FloorDivSI,
            "maxsi" => MaxSI,
            "maxui" => MaxUI,
            "minsi" => MinSI,
            "minui" => MinUI,
            "addui_extended" => AddUIExt,
            "muli_extended" => MulUIExt,
            "mulsi_extended" => MulSIExt,

            "addf" => AddF,
            "subf" => SubF,
            "mulf" => MulF,
            "divf" => DivF,
            "remf" => RemF,
            "negf" => NegF,
            "maximumf" => MaximumF,
            "minimumf" => MinimumF,
            "maxnumf" => MaxNumF,
            "minnumf" => MinNumF,

            "const" => Const,
            "trunci" => TruncI,
            "extsi" => ExtSI,
            "extui" => ExtUI,
            "bitcast" => BitCast,
            "sitofp" => SIToF,
            "uitofp" => UIToF,
            "fptosi" => FToSI,
            "fptoui" => FToUI,
            "truncf" => TruncF,
            "extf" => ExtF,
            "index_cast" => IndexCast,
            "index_castui" => IndexCastUI,
            "scaling_extf" => ScalingExtF,
            "scaling_truncf" => ScalingTruncF,

            "cmpi" => CmpI,
            "cmpf" => CmpF,
            "select" => Select,

            _ => return None,
        })
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        use ir::ArithOpKind;

        let op_str = Writer::string(module, op.op_name);
        match ArithOpKind::classify(op_str) {
            ArithOpKind::CmpI | ArithOpKind::CmpF => dump_arith_cmp(writer, ctx, module, op),
            ArithOpKind::Cast => dump_arith_cast(writer, ctx, module, op),
            _ => writer.write_generic_op(ctx, module, op),
        }
    }
}

// == Arith-specific dump helpers

fn get_predicate<'a>(ctx: &'a Context, module: &'a IrModule, op: &Op) -> Option<&'a str> {
    if !op.attrs.is_valid() {
        return None;
    }
    ctx.get_attr(op.attrs)?.iter().find_map(|(k, v)| {
        if matches!(k, IrAttrKey::Ident(id, _) if module.get_ident(*id) == "predicate") {
            if let IrAttrValue::Str(s, _) = v {
                Some(Writer::string(module, *s))
            } else {
                None
            }
        } else {
            None
        }
    })
}

fn dump_arith_cmp(
    writer: &mut Writer<'_, '_>,
    ctx: &Context,
    module: &IrModule,
    op: &Op,
) -> std::fmt::Result {
    use std::fmt::Write as _;

    write!(writer, "{}", Writer::string(module, op.op_name))?;

    if let Some(pred) = get_predicate(ctx, module, op) {
        write!(writer, " {pred},")?;
    }

    for (i, operand) in op.operands.iter().enumerate() {
        if i == 0 {
            write!(writer, " ")?;
        } else {
            write!(writer, ", ")?;
        }
        writer.write_operand(ctx, module, operand)?;
    }

    if op.attrs.is_valid() {
        if let Some(dict) = ctx.get_attr(op.attrs) {
            let entries: Vec<_> = dict
                .iter()
                .filter(|(k, _)| {
                    !matches!(k, IrAttrKey::Ident(id, _) if module.get_ident(*id) == "predicate")
                })
                .cloned()
                .collect();
            if !entries.is_empty() {
                write!(writer, " ")?;
                writer.write_attr_dict_entries(ctx, module, &entries)?;
            }
        }
    }

    if let Some(sig) = &op.type_sig {
        writer.write_type_sig(ctx, module, sig)?;
    }

    Ok(())
}

fn dump_arith_cast(
    writer: &mut Writer<'_, '_>,
    ctx: &Context,
    module: &IrModule,
    op: &Op,
) -> std::fmt::Result {
    use std::fmt::Write as _;

    write!(writer, "{}", Writer::string(module, op.op_name))?;

    for (i, operand) in op.operands.iter().enumerate() {
        if i == 0 {
            write!(writer, " ")?;
        } else {
            write!(writer, ", ")?;
        }
        writer.write_operand(ctx, module, operand)?;
    }

    if let Some(sig) = &op.type_sig {
        write!(writer, " : ")?;
        if let Some(&src) = sig.inputs.first() {
            writer.write_type(ctx, module, src)?;
        }
        if let Some(&dst) = sig.outputs.first() {
            write!(writer, " to ")?;
            writer.write_type(ctx, module, dst)?;
        }
    }

    Ok(())
}
