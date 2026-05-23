use dark_lang_common::value_store::{IdentifierId, StringLiteralId};

use super::{
    ids::{AttrId, BlockId, OpId, TypeId, ValueId},
    loc::IrLoc,
    operand::IrOperand,
    types::{IrTypeParam, IrTypeSig},
};

bitflags::bitflags! {
    /// IEEE 754 fast-math relaxation flags (mirrors MLIR arith::FastMathFlags).
    ///
    /// Written in source as:  `fastmath<reassoc,nnan>`
    /// All flags enabled:     `fastmath<fast>`
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
    pub struct FastMathFlags: u8 {
        /// Allow reassociation of floating-point operations.
        const REASSOC  = 1 << 0;
        /// Assume no NaN values.
        const NNAN     = 1 << 1;
        /// Assume no infinite values.
        const NINF     = 1 << 2;
        /// Allow ignoring the sign of zeros.
        const NSZ      = 1 << 3;
        /// Allow use of reciprocal instead of division.
        const ARCP     = 1 << 4;
        /// Allow floating-point contraction (e.g. fused multiply-add).
        const CONTRACT = 1 << 5;
        /// Allow approximate implementations of math functions.
        const AFN      = 1 << 6;
        /// All fast-math flags enabled.
        const FAST     = 0b0111_1111;
    }
}

impl FastMathFlags {
    /// Parse a single flag name into the corresponding bit.
    pub fn from_flag_name(name: &str) -> Option<Self> {
        Some(match name {
            "reassoc" => Self::REASSOC,
            "nnan" => Self::NNAN,
            "ninf" => Self::NINF,
            "nsz" => Self::NSZ,
            "arcp" => Self::ARCP,
            "contract" => Self::CONTRACT,
            "afn" => Self::AFN,
            "fast" => Self::FAST,
            "none" => Self::empty(),
            _ => return None,
        })
    }

    /// Emit as the comma-separated flag list inside `fastmath<...>`.
    pub fn as_flag_str(self) -> &'static str {
        if self.contains(Self::FAST) {
            return "fast";
        }
        // Handled dynamically by the dumper — this covers the common single-flag case.
        match self {
            Self::REASSOC => "reassoc",
            Self::NNAN => "nnan",
            Self::NINF => "ninf",
            Self::NSZ => "nsz",
            Self::ARCP => "arcp",
            Self::CONTRACT => "contract",
            Self::AFN => "afn",
            _ => "none",
        }
    }
}

#[derive(Debug)]
pub struct IrBlock {
    pub label: IdentifierId,
    pub args: Vec<ValueId>,
    pub ops: Vec<OpId>,
    pub preds: Vec<BlockId>,
    pub attrs: AttrId,
}

#[derive(Debug)]
pub struct IrOp {
    pub block: BlockId,
    pub results: Vec<ValueId>,
    pub op_name: StringLiteralId,
    pub dialect: Option<&'static str>,
    pub operands: Vec<IrOperand>,
    pub attrs: AttrId,
    pub type_sig: Option<IrTypeSig>,
    pub regions: Vec<IrRegion>,
    pub loc: Option<IrLoc>,
    pub fast_math: FastMathFlags,
    pub is_const: bool,
}

/// Determines how a region's blocks relate to each other.
///
/// | Kind    | Dominance | Multiple blocks | Used by              |
/// |---------|-----------|-----------------|----------------------|
/// | SSACFG  | required  | yes             | func bodies, loops   |
/// | Graph   | none      | yes             | modules, dataflow    |
/// | Callable| required  | yes             | closures, coroutines |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RegionKind {
    /// Standard SSA CFG — values must dominate uses. Default.
    #[default]
    SsaCfg,
    /// Graph region — no dominance requirement; ops may reference
    /// values defined anywhere within the region. Used for dataflow,
    /// module-level ops, and hardware design dialects.
    Graph,
    /// Callable region — a first-class function body that can be
    /// passed as a value. Implies SSA dominance.
    Callable,
}

#[derive(Debug)]
pub struct IrRegion {
    pub blocks: Vec<BlockId>,
    pub kind: RegionKind,
}

#[derive(Debug)]
pub struct IrParam {
    pub value: ValueId,
    pub ty: TypeId,
    pub name: IdentifierId,
    pub reg_hint: Option<IdentifierId>,
    pub is_const: bool,
}

#[derive(Debug)]
pub struct IrStructField {
    pub name: IdentifierId,
    pub ty: TypeId,
    pub attrs: AttrId,
}

#[derive(Debug)]
pub struct IrStructDef {
    pub name: IdentifierId,
    pub type_params: Vec<IrTypeParam>,
    pub fields: Vec<IrStructField>,
    pub attrs: AttrId,
}
