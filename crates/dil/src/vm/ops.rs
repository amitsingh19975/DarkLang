use crate::parser::ir::types::FloatKind;

pub type Reg = u16;
pub type BitWidth = u16;

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
pub enum VmOp {
    Const128 {
        dst: Reg,
        raw_bits: u128,
    },
    ConstWide {
        dst: Reg,
        rodata_offset: u32,
        bits: BitWidth,
    },

    IntBin {
        op: IntBinOp,
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        bits: BitWidth,
    },

    IntExt {
        op: IntExtOp,
        dst_lo: Reg,
        dst_hi: Reg,
        lhs: Reg,
        rhs: Reg,
        bits: BitWidth,
    },

    FloatBin {
        op: FloatBinOp,
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        kind: FloatKind,
    },

    NegF {
        dst: Reg,
        src: Reg,
        kind: FloatKind,
    },
    ScaleB {
        dst: Reg,
        src: Reg,
        exp_int: Reg,
        kind: FloatKind,
        exp_bits: BitWidth,
    },

    CmpI {
        pred: CmpIPred,
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        bits: BitWidth,
    },
    CmpF {
        pred: CmpFPred,
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        kind: FloatKind,
    },

    Select {
        dst: Reg,
        cond: Reg,
        true_val: Reg,
        false_val: Reg,
        bits: BitWidth,
        is_ref: bool,
    },

    ExtInt {
        dst: Reg,
        src: Reg,
        src_bits: BitWidth,
        dst_bits: BitWidth,
        signed: bool,
    },
    TruncInt {
        dst: Reg,
        src: Reg,
        src_bits: BitWidth,
        dst_bits: BitWidth,
    },
    CastFloat {
        dst: Reg,
        src: Reg,
        src_kind: FloatKind,
        dst_kind: FloatKind,
    },
    IntToFloat {
        dst: Reg,
        src: Reg,
        int_bits: BitWidth,
        float_kind: FloatKind,
        signed: bool,
    },
    FloatToInt {
        dst: Reg,
        src: Reg,
        float_kind: FloatKind,
        int_bits: BitWidth,
        signed: bool,
    },
    Bitcast {
        dst: Reg,
        src: Reg,
        bits: BitWidth,
    },

    MathFUnary {
        op: MathFUnaryOp,
        dst: Reg,
        src: Reg,
        kind: FloatKind,
    },

    MathFBin {
        op: MathFBinOp,
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        kind: FloatKind,
    },

    MathFma {
        dst: Reg,
        a: Reg,
        b: Reg,
        c: Reg,
        kind: FloatKind,
    },

    MathFPowI {
        dst: Reg,
        base_f: Reg,
        exp_i: Reg,
        kind: FloatKind,
        exp_bits: BitWidth,
    },
    MathFClass {
        op: MathFClassOp,
        dst: Reg,
        src: Reg,
        kind: FloatKind,
    },

    MathIUnary {
        op: MathIUnaryOp,
        dst: Reg,
        src: Reg,
        bits: BitWidth,
    },

    MathIPowI {
        dst: Reg,
        base: Reg,
        exp: Reg,
        bits: BitWidth,
    },
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntBinOp {
    Add,
    Sub,
    Mul,
    DivS,
    DivU,
    RemS,
    RemU,
    CeilDivS,
    CeilDivU,
    FloorDivS,
    And,
    Or,
    Xor,
    Shl,
    ShrS,
    ShrU,
    MaxS,
    MaxU,
    MinS,
    MinU,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Maximum,
    Minimum, // Propagates NaNs, -0.0 < +0.0 (MLIR arith.maximumf / minimumf)
    MaxNum,
    MinNum, // Returns non-NaN if one arg is NaN (MLIR arith.maxnumf / minnumf)
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntExtOp {
    AddUI, // arith.addui_extended -> (sum: iX, overflow: i1)
    MulSI, // arith.mulsi_extended -> (low: iX, high: iX)
    MulUI, // arith.mului_extended -> (low: iX, high: iX)
}

/// Matches MLIR arith::CmpIPredicate (0..9)
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpIPred {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

/// Matches MLIR arith::CmpFPredicate (0..15)
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpFPred {
    AlwaysFalse,
    Oeq,
    Ogt,
    Oge,
    Olt,
    Ole,
    One,
    Ord,
    Ueq,
    Ugt,
    Uge,
    Ult,
    Ule,
    Une,
    Uno,
    AlwaysTrue,
}

#[derive(Debug, Clone, Copy)]
pub enum ArithLowerRule {
    Const,
    IBin(IntBinOp),
    FBin(FloatBinOp),
    NegF,
    ScaleB,
    IExt(IntExtOp),
    CmpI,
    CmpF,
    Select,
    ExtInt { signed: bool },
    TruncInt,
    CastFloat,
    IntToFloat { signed: bool },
    FloatToInt { signed: bool },
    IndexCast { signed: bool },
    Bitcast,
}

pub const ARITH_RULES: &[(&str, ArithLowerRule)] = &[
    ("arith.constant", ArithLowerRule::Const),
    ("arith.addi", ArithLowerRule::IBin(IntBinOp::Add)),
    ("arith.subi", ArithLowerRule::IBin(IntBinOp::Sub)),
    ("arith.muli", ArithLowerRule::IBin(IntBinOp::Mul)),
    ("arith.divsi", ArithLowerRule::IBin(IntBinOp::DivS)),
    ("arith.divui", ArithLowerRule::IBin(IntBinOp::DivU)),
    ("arith.remsi", ArithLowerRule::IBin(IntBinOp::RemS)),
    ("arith.remui", ArithLowerRule::IBin(IntBinOp::RemU)),
    ("arith.ceildivsi", ArithLowerRule::IBin(IntBinOp::CeilDivS)),
    ("arith.ceildivui", ArithLowerRule::IBin(IntBinOp::CeilDivU)),
    (
        "arith.floordivsi",
        ArithLowerRule::IBin(IntBinOp::FloorDivS),
    ),
    ("arith.andi", ArithLowerRule::IBin(IntBinOp::And)),
    ("arith.ori", ArithLowerRule::IBin(IntBinOp::Or)),
    ("arith.xori", ArithLowerRule::IBin(IntBinOp::Xor)),
    ("arith.shli", ArithLowerRule::IBin(IntBinOp::Shl)),
    ("arith.shrsi", ArithLowerRule::IBin(IntBinOp::ShrS)),
    ("arith.shrui", ArithLowerRule::IBin(IntBinOp::ShrU)),
    ("arith.maxsi", ArithLowerRule::IBin(IntBinOp::MaxS)),
    ("arith.maxui", ArithLowerRule::IBin(IntBinOp::MaxU)),
    ("arith.minsi", ArithLowerRule::IBin(IntBinOp::MinS)),
    ("arith.minui", ArithLowerRule::IBin(IntBinOp::MinU)),
    ("arith.addf", ArithLowerRule::FBin(FloatBinOp::Add)),
    ("arith.subf", ArithLowerRule::FBin(FloatBinOp::Sub)),
    ("arith.mulf", ArithLowerRule::FBin(FloatBinOp::Mul)),
    ("arith.divf", ArithLowerRule::FBin(FloatBinOp::Div)),
    ("arith.remf", ArithLowerRule::FBin(FloatBinOp::Rem)),
    ("arith.maximumf", ArithLowerRule::FBin(FloatBinOp::Maximum)),
    ("arith.minimumf", ArithLowerRule::FBin(FloatBinOp::Minimum)),
    ("arith.maxnumf", ArithLowerRule::FBin(FloatBinOp::MaxNum)),
    ("arith.minnumf", ArithLowerRule::FBin(FloatBinOp::MinNum)),
    ("arith.negf", ArithLowerRule::NegF),
    ("arith.scaleb", ArithLowerRule::ScaleB),
    (
        "arith.addui_extended",
        ArithLowerRule::IExt(IntExtOp::AddUI),
    ),
    (
        "arith.mulsi_extended",
        ArithLowerRule::IExt(IntExtOp::MulSI),
    ),
    (
        "arith.mului_extended",
        ArithLowerRule::IExt(IntExtOp::MulUI),
    ),
    ("arith.cmpi", ArithLowerRule::CmpI),
    ("arith.cmpf", ArithLowerRule::CmpF),
    ("arith.select", ArithLowerRule::Select),
    ("arith.extsi", ArithLowerRule::ExtInt { signed: true }),
    ("arith.extui", ArithLowerRule::ExtInt { signed: false }),
    ("arith.trunci", ArithLowerRule::TruncInt),
    ("arith.extf", ArithLowerRule::CastFloat),
    ("arith.truncf", ArithLowerRule::CastFloat),
    ("arith.sitofp", ArithLowerRule::IntToFloat { signed: true }),
    ("arith.uitofp", ArithLowerRule::IntToFloat { signed: false }),
    ("arith.fptosi", ArithLowerRule::FloatToInt { signed: true }),
    ("arith.fptoui", ArithLowerRule::FloatToInt { signed: false }),
    (
        "arith.index_cast",
        ArithLowerRule::IndexCast { signed: true },
    ),
    (
        "arith.index_castui",
        ArithLowerRule::IndexCast { signed: false },
    ),
    ("arith.bitcast", ArithLowerRule::Bitcast),
];

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathFUnaryOp {
    AbsF,
    Ceil,
    Floor,
    Round,
    RoundEven,
    Trunc,
    Sqrt,
    Rsqrt,
    Cbrt,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Exp,
    Exp2,
    ExpM1,
    Log,
    Log2,
    Log10,
    Log1p,
    Erf,
    Erfc,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathFBinOp {
    Atan2,
    CopySign,
    PowF,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathFClassOp {
    IsFinite,
    IsInf,
    IsNaN,
    IsNormal,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathIUnaryOp {
    AbsI,  // math.absi
    Ctlz,  // math.ctlz (Count leading zeros in iX!)
    Cttz,  // math.cttz (Count trailing zeros in iX!)
    Ctpop, // math.ctpop (Population count of set bits in iX!)
}

#[derive(Debug, Clone, Copy)]
pub enum MathLowerRule {
    FUnary(MathFUnaryOp),
    FBin(MathFBinOp),
    Fma,
    FPowI,
    FClass(MathFClassOp),
    IUnary(MathIUnaryOp),
    IPowI,
}

pub const MATH_RULES: &[(&str, MathLowerRule)] = &[
    // --- Float Unary (30 ops) ---
    ("math.absf", MathLowerRule::FUnary(MathFUnaryOp::AbsF)),
    ("math.ceil", MathLowerRule::FUnary(MathFUnaryOp::Ceil)),
    ("math.floor", MathLowerRule::FUnary(MathFUnaryOp::Floor)),
    ("math.round", MathLowerRule::FUnary(MathFUnaryOp::Round)),
    (
        "math.roundeven",
        MathLowerRule::FUnary(MathFUnaryOp::RoundEven),
    ),
    ("math.trunc", MathLowerRule::FUnary(MathFUnaryOp::Trunc)),
    ("math.sqrt", MathLowerRule::FUnary(MathFUnaryOp::Sqrt)),
    ("math.rsqrt", MathLowerRule::FUnary(MathFUnaryOp::Rsqrt)),
    ("math.cbrt", MathLowerRule::FUnary(MathFUnaryOp::Cbrt)),
    ("math.sin", MathLowerRule::FUnary(MathFUnaryOp::Sin)),
    ("math.cos", MathLowerRule::FUnary(MathFUnaryOp::Cos)),
    ("math.tan", MathLowerRule::FUnary(MathFUnaryOp::Tan)),
    ("math.asin", MathLowerRule::FUnary(MathFUnaryOp::Asin)),
    ("math.acos", MathLowerRule::FUnary(MathFUnaryOp::Acos)),
    ("math.atan", MathLowerRule::FUnary(MathFUnaryOp::Atan)),
    ("math.sinh", MathLowerRule::FUnary(MathFUnaryOp::Sinh)),
    ("math.cosh", MathLowerRule::FUnary(MathFUnaryOp::Cosh)),
    ("math.tanh", MathLowerRule::FUnary(MathFUnaryOp::Tanh)),
    ("math.asinh", MathLowerRule::FUnary(MathFUnaryOp::Asinh)),
    ("math.acosh", MathLowerRule::FUnary(MathFUnaryOp::Acosh)),
    ("math.atanh", MathLowerRule::FUnary(MathFUnaryOp::Atanh)),
    ("math.exp", MathLowerRule::FUnary(MathFUnaryOp::Exp)),
    ("math.exp2", MathLowerRule::FUnary(MathFUnaryOp::Exp2)),
    ("math.expm1", MathLowerRule::FUnary(MathFUnaryOp::ExpM1)),
    ("math.log", MathLowerRule::FUnary(MathFUnaryOp::Log)),
    ("math.log2", MathLowerRule::FUnary(MathFUnaryOp::Log2)),
    ("math.log10", MathLowerRule::FUnary(MathFUnaryOp::Log10)),
    ("math.log1p", MathLowerRule::FUnary(MathFUnaryOp::Log1p)),
    ("math.erf", MathLowerRule::FUnary(MathFUnaryOp::Erf)),
    ("math.erfc", MathLowerRule::FUnary(MathFUnaryOp::Erfc)),
    // --- Float Binary & Mixed (4 ops) ---
    ("math.atan2", MathLowerRule::FBin(MathFBinOp::Atan2)),
    ("math.copysign", MathLowerRule::FBin(MathFBinOp::CopySign)),
    ("math.powf", MathLowerRule::FBin(MathFBinOp::PowF)),
    ("math.fpowi", MathLowerRule::FPowI),
    // --- Float Ternary (1 op) ---
    ("math.fma", MathLowerRule::Fma),
    // --- Float Classification -> i1 (4 ops) ---
    (
        "math.isfinite",
        MathLowerRule::FClass(MathFClassOp::IsFinite),
    ),
    ("math.isinf", MathLowerRule::FClass(MathFClassOp::IsInf)),
    ("math.isnan", MathLowerRule::FClass(MathFClassOp::IsNaN)),
    (
        "math.isnormal",
        MathLowerRule::FClass(MathFClassOp::IsNormal),
    ),
    // --- Integer Bit & Math Intrinsics on arbitrary iX (5 ops) ---
    ("math.absi", MathLowerRule::IUnary(MathIUnaryOp::AbsI)),
    ("math.ctlz", MathLowerRule::IUnary(MathIUnaryOp::Ctlz)),
    ("math.cttz", MathLowerRule::IUnary(MathIUnaryOp::Cttz)),
    ("math.ctpop", MathLowerRule::IUnary(MathIUnaryOp::Ctpop)),
    ("math.ipowi", MathLowerRule::IPowI),
];
