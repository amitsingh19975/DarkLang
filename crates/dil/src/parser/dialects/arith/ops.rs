//! The `arith` ops by shape of syntax.

/// What an op looks like, which decides how it parses, converts and prints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpClass {
    /// `arith.constant <attr>`
    Constant,
    /// `arith.addi %a, %b : T` on integers
    IntBinary,
    /// `arith.addf %a, %b : T` on floats
    FloatBinary,
    /// `arith.negf %a : T`
    FloatUnary,
    /// `arith.cmpi pred, %a, %b : T`
    CmpI,
    /// `arith.cmpf pred, %a, %b : T`
    CmpF,
    /// `arith.select %c, %a, %b : T`
    Select,
    /// `arith.extsi %a : S to D`
    Cast(Cast),
}

/// How a cast changes the type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    /// integer -> wider integer
    ExtInt,
    /// integer -> narrower integer
    TruncInt,
    /// float -> wider float
    ExtFloat,
    /// float -> narrower float
    TruncFloat,
    /// integer -> float
    IntToFloat,
    /// float -> integer
    FloatToInt,
    /// index <-> integer
    IndexCast,
    /// same size, other kind
    Bitcast,
}

const INT_BINARY: &[&str] = &[
    "arith.addi",
    "arith.subi",
    "arith.muli",
    "arith.divsi",
    "arith.divui",
    "arith.remsi",
    "arith.remui",
    "arith.ceildivsi",
    "arith.ceildivui",
    "arith.floordivsi",
    "arith.andi",
    "arith.ori",
    "arith.xori",
    "arith.shli",
    "arith.shrsi",
    "arith.shrui",
    "arith.maxsi",
    "arith.maxui",
    "arith.minsi",
    "arith.minui",
];

const FLOAT_BINARY: &[&str] = &[
    "arith.addf",
    "arith.subf",
    "arith.mulf",
    "arith.divf",
    "arith.remf",
    "arith.maximumf",
    "arith.minimumf",
    "arith.maxnumf",
    "arith.minnumf",
];

const CASTS: &[(&str, Cast)] = &[
    ("arith.extsi", Cast::ExtInt),
    ("arith.extui", Cast::ExtInt),
    ("arith.trunci", Cast::TruncInt),
    ("arith.extf", Cast::ExtFloat),
    ("arith.truncf", Cast::TruncFloat),
    ("arith.sitofp", Cast::IntToFloat),
    ("arith.uitofp", Cast::IntToFloat),
    ("arith.fptosi", Cast::FloatToInt),
    ("arith.fptoui", Cast::FloatToInt),
    ("arith.index_cast", Cast::IndexCast),
    ("arith.index_castui", Cast::IndexCast),
    ("arith.bitcast", Cast::Bitcast),
];

pub(crate) const INT_PREDICATES: &[&str] = &[
    "eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge",
];

pub(crate) const FLOAT_PREDICATES: &[&str] = &[
    "false", "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule", "une",
    "uno", "true",
];

pub(crate) const ALL: &[&str] = &[
    "arith.constant",
    "arith.addi",
    "arith.subi",
    "arith.muli",
    "arith.divsi",
    "arith.divui",
    "arith.remsi",
    "arith.remui",
    "arith.ceildivsi",
    "arith.ceildivui",
    "arith.floordivsi",
    "arith.andi",
    "arith.ori",
    "arith.xori",
    "arith.shli",
    "arith.shrsi",
    "arith.shrui",
    "arith.maxsi",
    "arith.maxui",
    "arith.minsi",
    "arith.minui",
    "arith.addf",
    "arith.subf",
    "arith.mulf",
    "arith.divf",
    "arith.remf",
    "arith.maximumf",
    "arith.minimumf",
    "arith.maxnumf",
    "arith.minnumf",
    "arith.negf",
    "arith.scaleb",
    "arith.addui_extended",
    "arith.mulsi_extended",
    "arith.mului_extended",
    "arith.cmpi",
    "arith.cmpf",
    "arith.select",
    "arith.extsi",
    "arith.extui",
    "arith.trunci",
    "arith.extf",
    "arith.truncf",
    "arith.sitofp",
    "arith.uitofp",
    "arith.fptosi",
    "arith.fptoui",
    "arith.index_cast",
    "arith.index_castui",
    "arith.bitcast",
    "arith.assume_range",
];

pub(crate) fn classify(name: &str) -> Option<OpClass> {
    if name == "arith.constant" {
        return Some(OpClass::Constant);
    }
    if INT_BINARY.contains(&name) {
        return Some(OpClass::IntBinary);
    }
    if FLOAT_BINARY.contains(&name) {
        return Some(OpClass::FloatBinary);
    }
    match name {
        "arith.negf" => return Some(OpClass::FloatUnary),
        "arith.cmpi" => return Some(OpClass::CmpI),
        "arith.cmpf" => return Some(OpClass::CmpF),
        "arith.select" => return Some(OpClass::Select),
        _ => {}
    }
    CASTS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, cast)| OpClass::Cast(cast))
}
