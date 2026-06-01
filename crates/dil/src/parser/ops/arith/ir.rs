/// Arith dialect IR types - predicates, op categories.
/// Kept separate from `mod.rs` (dialect registration) and `cst_parser.rs` (parsing).

// == Comparison predicates

/// Integer comparison predicates for `arith.cmpi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpIPredicate {
    Eq,  // ==
    Ne,  // !=
    Slt, // signed <
    Sle, // signed <=
    Sgt, // signed >
    Sge, // signed >=
    Ult, // unsigned <
    Ule, // unsigned <=
    Ugt, // unsigned >
    Uge, // unsigned >=
}

impl CmpIPredicate {
    pub fn from_str(s: &str) -> Option<Self> {
        Some(match s {
            "eq" => Self::Eq,
            "ne" => Self::Ne,
            "slt" => Self::Slt,
            "sle" => Self::Sle,
            "sgt" => Self::Sgt,
            "sge" => Self::Sge,
            "ult" => Self::Ult,
            "ule" => Self::Ule,
            "ugt" => Self::Ugt,
            "uge" => Self::Uge,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Slt => "slt",
            Self::Sle => "sle",
            Self::Sgt => "sgt",
            Self::Sge => "sge",
            Self::Ult => "ult",
            Self::Ule => "ule",
            Self::Ugt => "ugt",
            Self::Uge => "uge",
        }
    }
}

/// Floating-point comparison predicates for `arith.cmpf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpFPredicate {
    False, // always false
    Oeq,   // ordered ==
    Ogt,   // ordered >
    Oge,   // ordered >=
    Olt,   // ordered <
    Ole,   // ordered <=
    One,   // ordered !=
    Ord,   // ordered (no NaN)
    Ueq,   // unordered ==
    Ugt,   // unordered >
    Uge,   // unordered >=
    Ult,   // unordered <
    Ule,   // unordered <=
    Une,   // unordered !=
    Uno,   // unordered (NaN)
    True,  // always true
}

impl CmpFPredicate {
    pub fn from_str(s: &str) -> Option<Self> {
        Some(match s {
            "false" => Self::False,
            "oeq" => Self::Oeq,
            "ogt" => Self::Ogt,
            "oge" => Self::Oge,
            "olt" => Self::Olt,
            "ole" => Self::Ole,
            "one" => Self::One,
            "ord" => Self::Ord,
            "ueq" => Self::Ueq,
            "ugt" => Self::Ugt,
            "uge" => Self::Uge,
            "ult" => Self::Ult,
            "ule" => Self::Ule,
            "une" => Self::Une,
            "uno" => Self::Uno,
            "true" => Self::True,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::False => "false",
            Self::Oeq => "oeq",
            Self::Ogt => "ogt",
            Self::Oge => "oge",
            Self::Olt => "olt",
            Self::Ole => "ole",
            Self::One => "one",
            Self::Ord => "ord",
            Self::Ueq => "ueq",
            Self::Ugt => "ugt",
            Self::Uge => "uge",
            Self::Ult => "ult",
            Self::Ule => "ule",
            Self::Une => "une",
            Self::Uno => "uno",
            Self::True => "true",
        }
    }
}

// == Op category

/// What syntactic shape an arith op uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArithOpKind {
    /// `%r = arith.const <literal> [: !type]`
    Const,
    /// `%r = arith.addi %a, %b : !type`  - two SSA operands, one result, same type
    Binary,
    /// `%r0, %r1 = arith.muli_extended %a, %b : !type`
    /// Two results, both same type as operands.
    BinaryExtended,
    /// `%r0, %r1 = arith.addui_extended %a, %b : !type`
    /// Two results: result0 = operand type, result1 = !bool (overflow bit).
    AdduiExtended,
    /// `%r = arith.negf %a : !type`       - one SSA operand, one type
    Unary,
    /// `%r = arith.cmpi <pred>, %a, %b : !type`
    CmpI,
    /// `%r = arith.cmpf <pred>, %a, %b : !type`
    CmpF,
    /// `%r = arith.extsi %a : !src to !dst`
    Cast,
    /// `%r = arith.select %cond, %a, %b : !type`
    Select,
}

impl ArithOpKind {
    pub fn classify(op: &str) -> Self {
        let name = op.strip_prefix("arith.").unwrap_or(op);
        match name {
            "const" => Self::Const,

            "addi" | "subi" | "muli" | "divui" | "divsi" | "remui" | "remsi" | "ceildivsi"
            | "ceildivui" | "floordivsi" | "andi" | "ori" | "xori" | "shli" | "shrui" | "shrsi"
            | "maxsi" | "maxui" | "minsi" | "minui" | "addf" | "subf" | "mulf" | "divf"
            | "remf" | "maximumf" | "minimumf" | "maxnumf" | "minnumf" => Self::Binary,

            "muli_extended" | "mulsi_extended" => Self::BinaryExtended,
            "addui_extended" => Self::AdduiExtended,

            "negf" => Self::Unary,

            "cmpi" => Self::CmpI,
            "cmpf" => Self::CmpF,

            "extsi" | "extui" | "extf" | "truncf" | "trunci" | "sitofp" | "uitofp" | "fptosi"
            | "fptoui" | "bitcast" | "index_cast" | "index_castui" | "scaling_extf"
            | "scaling_truncf" => Self::Cast,

            "select" => Self::Select,

            _ => Self::Binary, // safe fallback
        }
    }
}
