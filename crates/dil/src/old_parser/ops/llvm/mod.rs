use crate::parser::{
    ir::{block::Op, context::Context, dumper::Writer, module::IrModule},
    op::{CallInterface, IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LlvmOp {
    Func,
    Return,
    Br,
    CondBr,
    Switch,
    Call,
    Invoke,
    Landingpad,
    Resume,
    Unreachable,
    Add,
    Sub,
    Mul,
    Udiv,
    Sdiv,
    Urem,
    Srem,
    And,
    Or,
    Xor,
    Shl,
    Lshr,
    Ashr,
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    Frem,
    Fneg,
    Icmp,
    Fcmp,
    Alloca,
    Load,
    Store,
    Getelementptr,
    Bitcast,
    Addrspacecast,
    Ptrtoint,
    Inttoptr,
    Zext,
    Sext,
    Trunc,
    Fpext,
    Fptrunc,
    Fptosi,
    Fptoui,
    Sitofp,
    Uitofp,
    Select,
    Insertvalue,
    Extractvalue,
    MlirConstant,
    MlirUndef,
    MlirNull,
    MlirZero,
    MlirGlobal,
    MlirAddressof,
    MlirGlobalCtors,
    MlirGlobalDtors,
    Atomicrmw,
    Cmpxchg,
    Fence,
    Freeze,
    Extractelement,
    Insertelement,
    Shufflevector,
    IntrMemcpy,
    IntrMemset,
    IntrMemmove,
    IntrSqrt,
    IntrPowi,
    IntrSin,
    IntrCos,
    IntrPow,
    IntrExp,
    IntrExp2,
    IntrLog,
    IntrLog10,
    IntrLog2,
    IntrFabs,
    IntrMinnum,
    IntrMaxnum,
    IntrMinimum,
    IntrMaximum,
    IntrCopysign,
    IntrFloor,
    IntrCeil,
    IntrTrunc,
    IntrRint,
    IntrRound,
    IntrRoundeven,
    IntrFma,
    IntrFmuladd,
    IntrSaddWithOverflow,
    IntrUaddWithOverflow,
    IntrSsubWithOverflow,
    IntrUsubWithOverflow,
    IntrSmulWithOverflow,
    IntrUmulWithOverflow,
    IntrSaddSat,
    IntrUaddSat,
    IntrSsubSat,
    IntrUsubSat,
    IntrBitreverse,
    IntrBswap,
    IntrCtpop,
    IntrCtlz,
    IntrCttz,
    IntrFshl,
    IntrFshr,
    IntrPrefetch,
    IntrAssume,
    IntrExpect,
    IntrVaStart,
    IntrVaEnd,
    IntrVaCopy,
    IntrLifetimeStart,
    IntrLifetimeEnd,
    IntrStacksave,
    IntrStackrestore,
    IntrGetActiveLaneMask,
    IntrMaskedLoad,
    IntrMaskedStore,
    IntrMaskedGather,
    IntrMaskedScatter,
    IntrExperimentalVpReduceAdd,
    IntrVscale,
}

impl LlvmOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "llvm.func" => Self::Func,
            "llvm.return" => Self::Return,
            "llvm.br" => Self::Br,
            "llvm.cond_br" => Self::CondBr,
            "llvm.switch" => Self::Switch,
            "llvm.call" => Self::Call,
            "llvm.invoke" => Self::Invoke,
            "llvm.landingpad" => Self::Landingpad,
            "llvm.resume" => Self::Resume,
            "llvm.unreachable" => Self::Unreachable,
            "llvm.add" => Self::Add,
            "llvm.sub" => Self::Sub,
            "llvm.mul" => Self::Mul,
            "llvm.udiv" => Self::Udiv,
            "llvm.sdiv" => Self::Sdiv,
            "llvm.urem" => Self::Urem,
            "llvm.srem" => Self::Srem,
            "llvm.and" => Self::And,
            "llvm.or" => Self::Or,
            "llvm.xor" => Self::Xor,
            "llvm.shl" => Self::Shl,
            "llvm.lshr" => Self::Lshr,
            "llvm.ashr" => Self::Ashr,
            "llvm.fadd" => Self::Fadd,
            "llvm.fsub" => Self::Fsub,
            "llvm.fmul" => Self::Fmul,
            "llvm.fdiv" => Self::Fdiv,
            "llvm.frem" => Self::Frem,
            "llvm.fneg" => Self::Fneg,
            "llvm.icmp" => Self::Icmp,
            "llvm.fcmp" => Self::Fcmp,
            "llvm.alloca" => Self::Alloca,
            "llvm.load" => Self::Load,
            "llvm.store" => Self::Store,
            "llvm.getelementptr" => Self::Getelementptr,
            "llvm.bitcast" => Self::Bitcast,
            "llvm.addrspacecast" => Self::Addrspacecast,
            "llvm.ptrtoint" => Self::Ptrtoint,
            "llvm.inttoptr" => Self::Inttoptr,
            "llvm.zext" => Self::Zext,
            "llvm.sext" => Self::Sext,
            "llvm.trunc" => Self::Trunc,
            "llvm.fpext" => Self::Fpext,
            "llvm.fptrunc" => Self::Fptrunc,
            "llvm.fptosi" => Self::Fptosi,
            "llvm.fptoui" => Self::Fptoui,
            "llvm.sitofp" => Self::Sitofp,
            "llvm.uitofp" => Self::Uitofp,
            "llvm.select" => Self::Select,
            "llvm.insertvalue" => Self::Insertvalue,
            "llvm.extractvalue" => Self::Extractvalue,
            "llvm.mlir.constant" => Self::MlirConstant,
            "llvm.mlir.undef" => Self::MlirUndef,
            "llvm.mlir.null" => Self::MlirNull,
            "llvm.mlir.zero" => Self::MlirZero,
            "llvm.mlir.global" => Self::MlirGlobal,
            "llvm.mlir.addressof" => Self::MlirAddressof,
            "llvm.mlir.global_ctors" => Self::MlirGlobalCtors,
            "llvm.mlir.global_dtors" => Self::MlirGlobalDtors,
            "llvm.atomicrmw" => Self::Atomicrmw,
            "llvm.cmpxchg" => Self::Cmpxchg,
            "llvm.fence" => Self::Fence,
            "llvm.freeze" => Self::Freeze,
            "llvm.extractelement" => Self::Extractelement,
            "llvm.insertelement" => Self::Insertelement,
            "llvm.shufflevector" => Self::Shufflevector,
            "llvm.intr.memcpy" => Self::IntrMemcpy,
            "llvm.intr.memset" => Self::IntrMemset,
            "llvm.intr.memmove" => Self::IntrMemmove,
            "llvm.intr.sqrt" => Self::IntrSqrt,
            "llvm.intr.powi" => Self::IntrPowi,
            "llvm.intr.sin" => Self::IntrSin,
            "llvm.intr.cos" => Self::IntrCos,
            "llvm.intr.pow" => Self::IntrPow,
            "llvm.intr.exp" => Self::IntrExp,
            "llvm.intr.exp2" => Self::IntrExp2,
            "llvm.intr.log" => Self::IntrLog,
            "llvm.intr.log10" => Self::IntrLog10,
            "llvm.intr.log2" => Self::IntrLog2,
            "llvm.intr.fabs" => Self::IntrFabs,
            "llvm.intr.minnum" => Self::IntrMinnum,
            "llvm.intr.maxnum" => Self::IntrMaxnum,
            "llvm.intr.minimum" => Self::IntrMinimum,
            "llvm.intr.maximum" => Self::IntrMaximum,
            "llvm.intr.copysign" => Self::IntrCopysign,
            "llvm.intr.floor" => Self::IntrFloor,
            "llvm.intr.ceil" => Self::IntrCeil,
            "llvm.intr.trunc" => Self::IntrTrunc,
            "llvm.intr.rint" => Self::IntrRint,
            "llvm.intr.round" => Self::IntrRound,
            "llvm.intr.roundeven" => Self::IntrRoundeven,
            "llvm.intr.fma" => Self::IntrFma,
            "llvm.intr.fmuladd" => Self::IntrFmuladd,
            "llvm.intr.sadd.with.overflow" => Self::IntrSaddWithOverflow,
            "llvm.intr.uadd.with.overflow" => Self::IntrUaddWithOverflow,
            "llvm.intr.ssub.with.overflow" => Self::IntrSsubWithOverflow,
            "llvm.intr.usub.with.overflow" => Self::IntrUsubWithOverflow,
            "llvm.intr.smul.with.overflow" => Self::IntrSmulWithOverflow,
            "llvm.intr.umul.with.overflow" => Self::IntrUmulWithOverflow,
            "llvm.intr.sadd.sat" => Self::IntrSaddSat,
            "llvm.intr.uadd.sat" => Self::IntrUaddSat,
            "llvm.intr.ssub.sat" => Self::IntrSsubSat,
            "llvm.intr.usub.sat" => Self::IntrUsubSat,
            "llvm.intr.bitreverse" => Self::IntrBitreverse,
            "llvm.intr.bswap" => Self::IntrBswap,
            "llvm.intr.ctpop" => Self::IntrCtpop,
            "llvm.intr.ctlz" => Self::IntrCtlz,
            "llvm.intr.cttz" => Self::IntrCttz,
            "llvm.intr.fshl" => Self::IntrFshl,
            "llvm.intr.fshr" => Self::IntrFshr,
            "llvm.intr.prefetch" => Self::IntrPrefetch,
            "llvm.intr.assume" => Self::IntrAssume,
            "llvm.intr.expect" => Self::IntrExpect,
            "llvm.intr.va_start" => Self::IntrVaStart,
            "llvm.intr.va_end" => Self::IntrVaEnd,
            "llvm.intr.va_copy" => Self::IntrVaCopy,
            "llvm.intr.lifetime.start" => Self::IntrLifetimeStart,
            "llvm.intr.lifetime.end" => Self::IntrLifetimeEnd,
            "llvm.intr.stacksave" => Self::IntrStacksave,
            "llvm.intr.stackrestore" => Self::IntrStackrestore,
            "llvm.intr.get.active.lane.mask" => Self::IntrGetActiveLaneMask,
            "llvm.intr.masked.load" => Self::IntrMaskedLoad,
            "llvm.intr.masked.store" => Self::IntrMaskedStore,
            "llvm.intr.masked.gather" => Self::IntrMaskedGather,
            "llvm.intr.masked.scatter" => Self::IntrMaskedScatter,
            "llvm.intr.experimental.vp.reduce.add" => Self::IntrExperimentalVpReduceAdd,
            "llvm.intr.vscale" => Self::IntrVscale,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Func => "llvm.func",
            Self::Return => "llvm.return",
            Self::Br => "llvm.br",
            Self::CondBr => "llvm.cond_br",
            Self::Switch => "llvm.switch",
            Self::Call => "llvm.call",
            Self::Invoke => "llvm.invoke",
            Self::Landingpad => "llvm.landingpad",
            Self::Resume => "llvm.resume",
            Self::Unreachable => "llvm.unreachable",
            Self::Add => "llvm.add",
            Self::Sub => "llvm.sub",
            Self::Mul => "llvm.mul",
            Self::Udiv => "llvm.udiv",
            Self::Sdiv => "llvm.sdiv",
            Self::Urem => "llvm.urem",
            Self::Srem => "llvm.srem",
            Self::And => "llvm.and",
            Self::Or => "llvm.or",
            Self::Xor => "llvm.xor",
            Self::Shl => "llvm.shl",
            Self::Lshr => "llvm.lshr",
            Self::Ashr => "llvm.ashr",
            Self::Fadd => "llvm.fadd",
            Self::Fsub => "llvm.fsub",
            Self::Fmul => "llvm.fmul",
            Self::Fdiv => "llvm.fdiv",
            Self::Frem => "llvm.frem",
            Self::Fneg => "llvm.fneg",
            Self::Icmp => "llvm.icmp",
            Self::Fcmp => "llvm.fcmp",
            Self::Alloca => "llvm.alloca",
            Self::Load => "llvm.load",
            Self::Store => "llvm.store",
            Self::Getelementptr => "llvm.getelementptr",
            Self::Bitcast => "llvm.bitcast",
            Self::Addrspacecast => "llvm.addrspacecast",
            Self::Ptrtoint => "llvm.ptrtoint",
            Self::Inttoptr => "llvm.inttoptr",
            Self::Zext => "llvm.zext",
            Self::Sext => "llvm.sext",
            Self::Trunc => "llvm.trunc",
            Self::Fpext => "llvm.fpext",
            Self::Fptrunc => "llvm.fptrunc",
            Self::Fptosi => "llvm.fptosi",
            Self::Fptoui => "llvm.fptoui",
            Self::Sitofp => "llvm.sitofp",
            Self::Uitofp => "llvm.uitofp",
            Self::Select => "llvm.select",
            Self::Insertvalue => "llvm.insertvalue",
            Self::Extractvalue => "llvm.extractvalue",
            Self::MlirConstant => "llvm.mlir.constant",
            Self::MlirUndef => "llvm.mlir.undef",
            Self::MlirNull => "llvm.mlir.null",
            Self::MlirZero => "llvm.mlir.zero",
            Self::MlirGlobal => "llvm.mlir.global",
            Self::MlirAddressof => "llvm.mlir.addressof",
            Self::MlirGlobalCtors => "llvm.mlir.global_ctors",
            Self::MlirGlobalDtors => "llvm.mlir.global_dtors",
            Self::Atomicrmw => "llvm.atomicrmw",
            Self::Cmpxchg => "llvm.cmpxchg",
            Self::Fence => "llvm.fence",
            Self::Freeze => "llvm.freeze",
            Self::Extractelement => "llvm.extractelement",
            Self::Insertelement => "llvm.insertelement",
            Self::Shufflevector => "llvm.shufflevector",
            Self::IntrMemcpy => "llvm.intr.memcpy",
            Self::IntrMemset => "llvm.intr.memset",
            Self::IntrMemmove => "llvm.intr.memmove",
            Self::IntrSqrt => "llvm.intr.sqrt",
            Self::IntrPowi => "llvm.intr.powi",
            Self::IntrSin => "llvm.intr.sin",
            Self::IntrCos => "llvm.intr.cos",
            Self::IntrPow => "llvm.intr.pow",
            Self::IntrExp => "llvm.intr.exp",
            Self::IntrExp2 => "llvm.intr.exp2",
            Self::IntrLog => "llvm.intr.log",
            Self::IntrLog10 => "llvm.intr.log10",
            Self::IntrLog2 => "llvm.intr.log2",
            Self::IntrFabs => "llvm.intr.fabs",
            Self::IntrMinnum => "llvm.intr.minnum",
            Self::IntrMaxnum => "llvm.intr.maxnum",
            Self::IntrMinimum => "llvm.intr.minimum",
            Self::IntrMaximum => "llvm.intr.maximum",
            Self::IntrCopysign => "llvm.intr.copysign",
            Self::IntrFloor => "llvm.intr.floor",
            Self::IntrCeil => "llvm.intr.ceil",
            Self::IntrTrunc => "llvm.intr.trunc",
            Self::IntrRint => "llvm.intr.rint",
            Self::IntrRound => "llvm.intr.round",
            Self::IntrRoundeven => "llvm.intr.roundeven",
            Self::IntrFma => "llvm.intr.fma",
            Self::IntrFmuladd => "llvm.intr.fmuladd",
            Self::IntrSaddWithOverflow => "llvm.intr.sadd.with.overflow",
            Self::IntrUaddWithOverflow => "llvm.intr.uadd.with.overflow",
            Self::IntrSsubWithOverflow => "llvm.intr.ssub.with.overflow",
            Self::IntrUsubWithOverflow => "llvm.intr.usub.with.overflow",
            Self::IntrSmulWithOverflow => "llvm.intr.smul.with.overflow",
            Self::IntrUmulWithOverflow => "llvm.intr.umul.with.overflow",
            Self::IntrSaddSat => "llvm.intr.sadd.sat",
            Self::IntrUaddSat => "llvm.intr.uadd.sat",
            Self::IntrSsubSat => "llvm.intr.ssub.sat",
            Self::IntrUsubSat => "llvm.intr.usub.sat",
            Self::IntrBitreverse => "llvm.intr.bitreverse",
            Self::IntrBswap => "llvm.intr.bswap",
            Self::IntrCtpop => "llvm.intr.ctpop",
            Self::IntrCtlz => "llvm.intr.ctlz",
            Self::IntrCttz => "llvm.intr.cttz",
            Self::IntrFshl => "llvm.intr.fshl",
            Self::IntrFshr => "llvm.intr.fshr",
            Self::IntrPrefetch => "llvm.intr.prefetch",
            Self::IntrAssume => "llvm.intr.assume",
            Self::IntrExpect => "llvm.intr.expect",
            Self::IntrVaStart => "llvm.intr.va_start",
            Self::IntrVaEnd => "llvm.intr.va_end",
            Self::IntrVaCopy => "llvm.intr.va_copy",
            Self::IntrLifetimeStart => "llvm.intr.lifetime.start",
            Self::IntrLifetimeEnd => "llvm.intr.lifetime.end",
            Self::IntrStacksave => "llvm.intr.stacksave",
            Self::IntrStackrestore => "llvm.intr.stackrestore",
            Self::IntrGetActiveLaneMask => "llvm.intr.get.active.lane.mask",
            Self::IntrMaskedLoad => "llvm.intr.masked.load",
            Self::IntrMaskedStore => "llvm.intr.masked.store",
            Self::IntrMaskedGather => "llvm.intr.masked.gather",
            Self::IntrMaskedScatter => "llvm.intr.masked.scatter",
            Self::IntrExperimentalVpReduceAdd => "llvm.intr.experimental.vp.reduce.add",
            Self::IntrVscale => "llvm.intr.vscale",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LlvmDialect;

impl IrDialect for LlvmDialect {
    fn name(&self) -> &'static str {
        "llvm"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("llvm.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            LlvmOp::Func.as_str(),
            LlvmOp::Return.as_str(),
            LlvmOp::Br.as_str(),
            LlvmOp::CondBr.as_str(),
            LlvmOp::Switch.as_str(),
            LlvmOp::Call.as_str(),
            LlvmOp::Invoke.as_str(),
            LlvmOp::Landingpad.as_str(),
            LlvmOp::Resume.as_str(),
            LlvmOp::Unreachable.as_str(),
            LlvmOp::Add.as_str(),
            LlvmOp::Sub.as_str(),
            LlvmOp::Mul.as_str(),
            LlvmOp::Udiv.as_str(),
            LlvmOp::Sdiv.as_str(),
            LlvmOp::Urem.as_str(),
            LlvmOp::Srem.as_str(),
            LlvmOp::And.as_str(),
            LlvmOp::Or.as_str(),
            LlvmOp::Xor.as_str(),
            LlvmOp::Shl.as_str(),
            LlvmOp::Lshr.as_str(),
            LlvmOp::Ashr.as_str(),
            LlvmOp::Fadd.as_str(),
            LlvmOp::Fsub.as_str(),
            LlvmOp::Fmul.as_str(),
            LlvmOp::Fdiv.as_str(),
            LlvmOp::Frem.as_str(),
            LlvmOp::Fneg.as_str(),
            LlvmOp::Icmp.as_str(),
            LlvmOp::Fcmp.as_str(),
            LlvmOp::Alloca.as_str(),
            LlvmOp::Load.as_str(),
            LlvmOp::Store.as_str(),
            LlvmOp::Getelementptr.as_str(),
            LlvmOp::Bitcast.as_str(),
            LlvmOp::Addrspacecast.as_str(),
            LlvmOp::Ptrtoint.as_str(),
            LlvmOp::Inttoptr.as_str(),
            LlvmOp::Zext.as_str(),
            LlvmOp::Sext.as_str(),
            LlvmOp::Trunc.as_str(),
            LlvmOp::Fpext.as_str(),
            LlvmOp::Fptrunc.as_str(),
            LlvmOp::Fptosi.as_str(),
            LlvmOp::Fptoui.as_str(),
            LlvmOp::Sitofp.as_str(),
            LlvmOp::Uitofp.as_str(),
            LlvmOp::Select.as_str(),
            LlvmOp::Insertvalue.as_str(),
            LlvmOp::Extractvalue.as_str(),
            LlvmOp::MlirConstant.as_str(),
            LlvmOp::MlirUndef.as_str(),
            LlvmOp::MlirNull.as_str(),
            LlvmOp::MlirZero.as_str(),
            LlvmOp::MlirGlobal.as_str(),
            LlvmOp::MlirAddressof.as_str(),
            LlvmOp::MlirGlobalCtors.as_str(),
            LlvmOp::MlirGlobalDtors.as_str(),
            LlvmOp::Atomicrmw.as_str(),
            LlvmOp::Cmpxchg.as_str(),
            LlvmOp::Fence.as_str(),
            LlvmOp::Freeze.as_str(),
            LlvmOp::Extractelement.as_str(),
            LlvmOp::Insertelement.as_str(),
            LlvmOp::Shufflevector.as_str(),
            LlvmOp::IntrMemcpy.as_str(),
            LlvmOp::IntrMemset.as_str(),
            LlvmOp::IntrMemmove.as_str(),
            LlvmOp::IntrSqrt.as_str(),
            LlvmOp::IntrPowi.as_str(),
            LlvmOp::IntrSin.as_str(),
            LlvmOp::IntrCos.as_str(),
            LlvmOp::IntrPow.as_str(),
            LlvmOp::IntrExp.as_str(),
            LlvmOp::IntrExp2.as_str(),
            LlvmOp::IntrLog.as_str(),
            LlvmOp::IntrLog10.as_str(),
            LlvmOp::IntrLog2.as_str(),
            LlvmOp::IntrFabs.as_str(),
            LlvmOp::IntrMinnum.as_str(),
            LlvmOp::IntrMaxnum.as_str(),
            LlvmOp::IntrMinimum.as_str(),
            LlvmOp::IntrMaximum.as_str(),
            LlvmOp::IntrCopysign.as_str(),
            LlvmOp::IntrFloor.as_str(),
            LlvmOp::IntrCeil.as_str(),
            LlvmOp::IntrTrunc.as_str(),
            LlvmOp::IntrRint.as_str(),
            LlvmOp::IntrRound.as_str(),
            LlvmOp::IntrRoundeven.as_str(),
            LlvmOp::IntrFma.as_str(),
            LlvmOp::IntrFmuladd.as_str(),
            LlvmOp::IntrSaddWithOverflow.as_str(),
            LlvmOp::IntrUaddWithOverflow.as_str(),
            LlvmOp::IntrSsubWithOverflow.as_str(),
            LlvmOp::IntrUsubWithOverflow.as_str(),
            LlvmOp::IntrSmulWithOverflow.as_str(),
            LlvmOp::IntrUmulWithOverflow.as_str(),
            LlvmOp::IntrSaddSat.as_str(),
            LlvmOp::IntrUaddSat.as_str(),
            LlvmOp::IntrSsubSat.as_str(),
            LlvmOp::IntrUsubSat.as_str(),
            LlvmOp::IntrBitreverse.as_str(),
            LlvmOp::IntrBswap.as_str(),
            LlvmOp::IntrCtpop.as_str(),
            LlvmOp::IntrCtlz.as_str(),
            LlvmOp::IntrCttz.as_str(),
            LlvmOp::IntrFshl.as_str(),
            LlvmOp::IntrFshr.as_str(),
            LlvmOp::IntrPrefetch.as_str(),
            LlvmOp::IntrAssume.as_str(),
            LlvmOp::IntrExpect.as_str(),
            LlvmOp::IntrVaStart.as_str(),
            LlvmOp::IntrVaEnd.as_str(),
            LlvmOp::IntrVaCopy.as_str(),
            LlvmOp::IntrLifetimeStart.as_str(),
            LlvmOp::IntrLifetimeEnd.as_str(),
            LlvmOp::IntrStacksave.as_str(),
            LlvmOp::IntrStackrestore.as_str(),
            LlvmOp::IntrGetActiveLaneMask.as_str(),
            LlvmOp::IntrMaskedLoad.as_str(),
            LlvmOp::IntrMaskedStore.as_str(),
            LlvmOp::IntrMaskedGather.as_str(),
            LlvmOp::IntrMaskedScatter.as_str(),
            LlvmOp::IntrExperimentalVpReduceAdd.as_str(),
            LlvmOp::IntrVscale.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        LlvmOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match LlvmOp::parse(name) {
            // ── Terminators ───────────────────────────────────────────────────
            Some(LlvmOp::Unreachable) => {
                OpFlags::IS_TERMINATOR | OpFlags::NORETURN | OpFlags::IS_TRAP
            }
            Some(LlvmOp::Return) => OpFlags::IS_TERMINATOR | OpFlags::IS_RETURN,
            Some(LlvmOp::Br | LlvmOp::CondBr | LlvmOp::Switch) => {
                OpFlags::IS_TERMINATOR | OpFlags::IS_BRANCH
            }
            // llvm.resume terminates a landing-pad block (EH resume).
            Some(LlvmOp::Resume) => OpFlags::IS_TERMINATOR,
            // llvm.invoke is a call that branches to a normal or unwind successor.
            Some(LlvmOp::Invoke) => {
                OpFlags::IS_TERMINATOR
                    | OpFlags::IS_BRANCH
                    | OpFlags::IS_CALL
                    | OpFlags::MAY_LOAD
                    | OpFlags::MAY_STORE
            }

            // ── Calls ─────────────────────────────────────────────────────────
            Some(LlvmOp::Call) => OpFlags::IS_CALL | OpFlags::MAY_LOAD | OpFlags::MAY_STORE,

            // ── Memory ────────────────────────────────────────────────────────
            Some(LlvmOp::Load) => OpFlags::MAY_LOAD,
            Some(LlvmOp::Store) => OpFlags::MAY_STORE,
            // Stack allocation — side-effectful (mutates the stack frame).
            Some(LlvmOp::Alloca) => OpFlags::MAY_STORE,
            // Atomic RMW and CAS always do a load and a store.
            Some(LlvmOp::Atomicrmw | LlvmOp::Cmpxchg) => {
                OpFlags::MAY_LOAD | OpFlags::MAY_STORE
            }
            // Memory intrinsics that touch arbitrary memory.
            Some(
                LlvmOp::IntrMemcpy
                | LlvmOp::IntrMemmove
                | LlvmOp::IntrMemset
                | LlvmOp::IntrVaStart
                | LlvmOp::IntrVaEnd
                | LlvmOp::IntrVaCopy
                | LlvmOp::IntrStacksave
                | LlvmOp::IntrStackrestore,
            ) => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            Some(LlvmOp::IntrPrefetch) => OpFlags::MAY_LOAD,

            // ── Pure integer arithmetic & logic ───────────────────────────────
            Some(
                LlvmOp::Add
                | LlvmOp::Sub
                | LlvmOp::Mul
                | LlvmOp::Udiv
                | LlvmOp::Sdiv
                | LlvmOp::Urem
                | LlvmOp::Srem
                | LlvmOp::And
                | LlvmOp::Or
                | LlvmOp::Xor
                | LlvmOp::Shl
                | LlvmOp::Lshr
                | LlvmOp::Ashr
                | LlvmOp::Icmp,
            ) => OpFlags::PURE,

            // ── Pure FP arithmetic (may raise IEEE exception) ─────────────────
            Some(
                LlvmOp::Fadd
                | LlvmOp::Fsub
                | LlvmOp::Fmul
                | LlvmOp::Fdiv
                | LlvmOp::Frem
                | LlvmOp::Fneg
                | LlvmOp::Fcmp
                | LlvmOp::Fpext
                | LlvmOp::Fptrunc,
            ) => OpFlags::PURE | OpFlags::MAY_RAISE_FP_EXC,

            // ── Pure casts & GEP ──────────────────────────────────────────────
            Some(
                LlvmOp::Bitcast
                | LlvmOp::Addrspacecast
                | LlvmOp::Ptrtoint
                | LlvmOp::Inttoptr
                | LlvmOp::Zext
                | LlvmOp::Sext
                | LlvmOp::Trunc
                | LlvmOp::Fptosi
                | LlvmOp::Fptoui
                | LlvmOp::Sitofp
                | LlvmOp::Uitofp
                | LlvmOp::Getelementptr,
            ) => OpFlags::PURE,

            // ── Pure value construction / selection ───────────────────────────
            Some(
                LlvmOp::Select
                | LlvmOp::Insertvalue
                | LlvmOp::Extractvalue
                | LlvmOp::MlirConstant
                | LlvmOp::MlirUndef
                | LlvmOp::MlirNull
                | LlvmOp::MlirZero
                | LlvmOp::MlirAddressof
                | LlvmOp::Freeze
                | LlvmOp::Extractelement
                | LlvmOp::Insertelement
                | LlvmOp::Shufflevector,
            ) => OpFlags::PURE,

            // ── Pure integer intrinsics ───────────────────────────────────────
            Some(
                LlvmOp::IntrBitreverse
                | LlvmOp::IntrBswap
                | LlvmOp::IntrCtpop
                | LlvmOp::IntrCtlz
                | LlvmOp::IntrCttz
                | LlvmOp::IntrFshl
                | LlvmOp::IntrFshr
                | LlvmOp::IntrVscale
                | LlvmOp::IntrSaddWithOverflow
                | LlvmOp::IntrUaddWithOverflow
                | LlvmOp::IntrSsubWithOverflow
                | LlvmOp::IntrUsubWithOverflow
                | LlvmOp::IntrSmulWithOverflow
                | LlvmOp::IntrUmulWithOverflow
                | LlvmOp::IntrSaddSat
                | LlvmOp::IntrUaddSat
                | LlvmOp::IntrSsubSat
                | LlvmOp::IntrUsubSat
                | LlvmOp::IntrExpect,
            ) => OpFlags::PURE,

            // ── Pure FP intrinsics (may raise IEEE exception) ─────────────────
            Some(
                LlvmOp::IntrSqrt
                | LlvmOp::IntrPowi
                | LlvmOp::IntrSin
                | LlvmOp::IntrCos
                | LlvmOp::IntrPow
                | LlvmOp::IntrExp
                | LlvmOp::IntrExp2
                | LlvmOp::IntrLog
                | LlvmOp::IntrLog10
                | LlvmOp::IntrLog2
                | LlvmOp::IntrFabs
                | LlvmOp::IntrMinnum
                | LlvmOp::IntrMaxnum
                | LlvmOp::IntrMinimum
                | LlvmOp::IntrMaximum
                | LlvmOp::IntrCopysign
                | LlvmOp::IntrFloor
                | LlvmOp::IntrCeil
                | LlvmOp::IntrTrunc
                | LlvmOp::IntrRint
                | LlvmOp::IntrRound
                | LlvmOp::IntrRoundeven
                | LlvmOp::IntrFma
                | LlvmOp::IntrFmuladd,
            ) => OpFlags::PURE | OpFlags::MAY_RAISE_FP_EXC,

            // ── Hints / metadata — no observable effect ───────────────────────
            Some(LlvmOp::IntrAssume | LlvmOp::IntrLifetimeStart | LlvmOp::IntrLifetimeEnd) => {
                OpFlags::empty()
            }

            // ── Structural ────────────────────────────────────────────────────
            // llvm.func has a callable region (params + SSA body).
            Some(LlvmOp::Func) => OpFlags::HAS_CALLABLE_REGION,

            // llvm.fence, landingpad, module-level globals, and anything else.
            _ => OpFlags::empty(),
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op)
    }

    fn call_info(&self, module: &IrModule, op: &Op) -> Option<CallInterface> {
        // `llvm.call` and `llvm.invoke` are calls; `from_generic` skips the
        // invoke's `^normal`/`^unwind` block-ref successors.
        match LlvmOp::parse(module.get_string(op.op_name))? {
            LlvmOp::Call | LlvmOp::Invoke => CallInterface::from_generic(op),
            _ => None,
        }
    }
}
