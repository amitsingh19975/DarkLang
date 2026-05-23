use dark_lang_common::index::Index;

use crate::parser::{
    ir::{
        attr::{IrAttrKey, IrAttrValue},
        block::IrOp,
        context::Context,
        dumper::Writer,
        module::IrModule,
    },
    op::{IrDialect, MatchRule, OpFlags, ParseContext},
};

pub mod cst_parser;
pub mod ir;

// == Op enum

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArithOp {
    // Const
    Const,
    // Integer arithmetic (binary)
    Addi, Subi, Muli, Divui, Divsi, Remui, Remsi,
    Ceildivsi, Ceildivui, Floordivsi,
    MuliExtended, MulsiExtended, AdduiExtended,
    // Integer bitwise (binary)
    Andi, Ori, Xori, Shli, Shrui, Shrsi,
    // Integer comparison
    CmpI,
    // Integer min/max (binary)
    Maxsi, Maxui, Minsi, Minui,
    // Float arithmetic (binary)
    Addf, Subf, Mulf, Divf, Remf,
    Maximumf, Minimumf, Maxnumf, Minnumf,
    // Float unary
    Negf,
    // Float comparison
    CmpF,
    // Casts
    Extsi, Extui, Extf, Truncf, Trunci,
    Sitofp, Uitofp, Fptosi, Fptoui,
    Bitcast, IndexCast, IndexCastui,
    ScalingExtf, ScalingTruncf,
    // Misc
    Select,
}

impl ArithOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "arith.const"           => Self::Const,
            "arith.addi"            => Self::Addi,
            "arith.subi"            => Self::Subi,
            "arith.muli"            => Self::Muli,
            "arith.divui"           => Self::Divui,
            "arith.divsi"           => Self::Divsi,
            "arith.remui"           => Self::Remui,
            "arith.remsi"           => Self::Remsi,
            "arith.ceildivsi"       => Self::Ceildivsi,
            "arith.ceildivui"       => Self::Ceildivui,
            "arith.floordivsi"      => Self::Floordivsi,
            "arith.muli_extended"   => Self::MuliExtended,
            "arith.mulsi_extended"  => Self::MulsiExtended,
            "arith.addui_extended"  => Self::AdduiExtended,
            "arith.andi"            => Self::Andi,
            "arith.ori"             => Self::Ori,
            "arith.xori"            => Self::Xori,
            "arith.shli"            => Self::Shli,
            "arith.shrui"           => Self::Shrui,
            "arith.shrsi"           => Self::Shrsi,
            "arith.cmpi"            => Self::CmpI,
            "arith.maxsi"           => Self::Maxsi,
            "arith.maxui"           => Self::Maxui,
            "arith.minsi"           => Self::Minsi,
            "arith.minui"           => Self::Minui,
            "arith.addf"            => Self::Addf,
            "arith.subf"            => Self::Subf,
            "arith.mulf"            => Self::Mulf,
            "arith.divf"            => Self::Divf,
            "arith.remf"            => Self::Remf,
            "arith.negf"            => Self::Negf,
            "arith.maximumf"        => Self::Maximumf,
            "arith.minimumf"        => Self::Minimumf,
            "arith.maxnumf"         => Self::Maxnumf,
            "arith.minnumf"         => Self::Minnumf,
            "arith.cmpf"            => Self::CmpF,
            "arith.extsi"           => Self::Extsi,
            "arith.extui"           => Self::Extui,
            "arith.extf"            => Self::Extf,
            "arith.truncf"          => Self::Truncf,
            "arith.trunci"          => Self::Trunci,
            "arith.sitofp"          => Self::Sitofp,
            "arith.uitofp"          => Self::Uitofp,
            "arith.fptosi"          => Self::Fptosi,
            "arith.fptoui"          => Self::Fptoui,
            "arith.bitcast"         => Self::Bitcast,
            "arith.index_cast"      => Self::IndexCast,
            "arith.index_castui"    => Self::IndexCastui,
            "arith.scaling_extf"    => Self::ScalingExtf,
            "arith.scaling_truncf"  => Self::ScalingTruncf,
            "arith.select"          => Self::Select,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Const          => "arith.const",
            Self::Addi           => "arith.addi",
            Self::Subi           => "arith.subi",
            Self::Muli           => "arith.muli",
            Self::Divui          => "arith.divui",
            Self::Divsi          => "arith.divsi",
            Self::Remui          => "arith.remui",
            Self::Remsi          => "arith.remsi",
            Self::Ceildivsi      => "arith.ceildivsi",
            Self::Ceildivui      => "arith.ceildivui",
            Self::Floordivsi     => "arith.floordivsi",
            Self::MuliExtended   => "arith.muli_extended",
            Self::MulsiExtended  => "arith.mulsi_extended",
            Self::AdduiExtended  => "arith.addui_extended",
            Self::Andi           => "arith.andi",
            Self::Ori            => "arith.ori",
            Self::Xori           => "arith.xori",
            Self::Shli           => "arith.shli",
            Self::Shrui          => "arith.shrui",
            Self::Shrsi          => "arith.shrsi",
            Self::CmpI           => "arith.cmpi",
            Self::Maxsi          => "arith.maxsi",
            Self::Maxui          => "arith.maxui",
            Self::Minsi          => "arith.minsi",
            Self::Minui          => "arith.minui",
            Self::Addf           => "arith.addf",
            Self::Subf           => "arith.subf",
            Self::Mulf           => "arith.mulf",
            Self::Divf           => "arith.divf",
            Self::Remf           => "arith.remf",
            Self::Negf           => "arith.negf",
            Self::Maximumf       => "arith.maximumf",
            Self::Minimumf       => "arith.minimumf",
            Self::Maxnumf        => "arith.maxnumf",
            Self::Minnumf        => "arith.minnumf",
            Self::CmpF           => "arith.cmpf",
            Self::Extsi          => "arith.extsi",
            Self::Extui          => "arith.extui",
            Self::Extf           => "arith.extf",
            Self::Truncf         => "arith.truncf",
            Self::Trunci         => "arith.trunci",
            Self::Sitofp         => "arith.sitofp",
            Self::Uitofp         => "arith.uitofp",
            Self::Fptosi         => "arith.fptosi",
            Self::Fptoui         => "arith.fptoui",
            Self::Bitcast        => "arith.bitcast",
            Self::IndexCast      => "arith.index_cast",
            Self::IndexCastui    => "arith.index_castui",
            Self::ScalingExtf    => "arith.scaling_extf",
            Self::ScalingTruncf  => "arith.scaling_truncf",
            Self::Select         => "arith.select",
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

    fn get_cst_parser(&self) -> Option<&dyn crate::parser::op::IrCstParser> {
        Some(self)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &IrOp,
        func: &crate::parser::ir::func::IrFunction,
    ) -> std::fmt::Result {
        use ir::ArithOpKind;

        let op_str = Writer::string(module, op.op_name);
        match ArithOpKind::classify(op_str) {
            ArithOpKind::CmpI | ArithOpKind::CmpF => {
                dump_arith_cmp(writer, ctx, module, op, func)
            }
            ArithOpKind::Cast => dump_arith_cast(writer, ctx, module, op, func),
            _ => writer.write_generic_op(ctx, module, op, func),
        }
    }
}

// == Arith-specific dump helpers

fn get_predicate<'a>(ctx: &'a Context, module: &'a IrModule, op: &IrOp) -> Option<&'a str> {
    if !op.attrs.is_valid() {
        return None;
    }
    ctx.get_attr(op.attrs)?.iter().find_map(|(k, v)| {
        if matches!(k, IrAttrKey::Ident(id) if module.get_ident(*id) == "predicate") {
            if let IrAttrValue::Str(s) = v {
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
    op: &IrOp,
    _func: &crate::parser::ir::func::IrFunction,
) -> std::fmt::Result {
    use std::fmt::Write as _;

    write!(writer, "{}", Writer::string(module, op.op_name))?;

    if let Some(pred) = get_predicate(ctx, module, op) {
        write!(writer, " {pred},")?;
    }

    for (i, operand) in op.operands.iter().enumerate() {
        if i == 0 { write!(writer, " ")?; } else { write!(writer, ", ")?; }
        writer.write_operand(ctx, module, operand)?;
    }

    if op.attrs.is_valid() {
        if let Some(dict) = ctx.get_attr(op.attrs) {
            let entries: Vec<_> = dict
                .iter()
                .filter(|(k, _)| {
                    !matches!(k, IrAttrKey::Ident(id) if module.get_ident(*id) == "predicate")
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
    op: &IrOp,
    _func: &crate::parser::ir::func::IrFunction,
) -> std::fmt::Result {
    use std::fmt::Write as _;

    write!(writer, "{}", Writer::string(module, op.op_name))?;

    for (i, operand) in op.operands.iter().enumerate() {
        if i == 0 { write!(writer, " ")?; } else { write!(writer, ", ")?; }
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
