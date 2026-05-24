use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum

/// Compile-time control-flow ops.
///
/// Unlike the `cf` dialect (runtime branches), `cfg` ops are evaluated at
/// compile time — their predicates must be `#const`.  They drive the
/// JIT-vs-native decision and reg-hint validation before lowering.
///
/// Rule: a `cfg.*` op's condition operand must provably be `#const` by the
/// time the elaboration pass runs; violating this is a compile-time error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CfgOp {
    /// `cfg.if %cond : !bool { ^then: ... } { ^else: ... }`
    ///
    /// Compile-time conditional.  Both branches are SSA-CFG regions.
    /// `%cond` must be `#const`.  Exactly two regions: taken-branch first,
    /// not-taken branch second.  Both must end with `cfg.yield`.
    ///
    /// If the branches produce values, `cfg.yield` carries them and the
    /// results of `cfg.if` are bound to the enclosing SSA values.
    If,

    /// `%r = cfg.select %cond, %a, %b : !bool, !T`
    ///
    /// Compile-time ternary select.  `%cond` must be `#const`.
    /// Equivalent to `cfg.if` with single-value branches but without regions —
    /// both `%a` and `%b` are already-computed values, not deferred branches.
    Select,

    /// `cfg.yield [%val : !T]`
    ///
    /// Terminator inside a `cfg.if` branch region.  Optionally carries a
    /// result value forwarded to the `cfg.if` result SSA value.
    /// Zero-operand form used when branches produce no value.
    Yield,
}

impl CfgOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "cfg.if"     => Self::If,
            "cfg.select" => Self::Select,
            "cfg.yield"  => Self::Yield,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::If     => "cfg.if",
            Self::Select => "cfg.select",
            Self::Yield  => "cfg.yield",
        }
    }
}

// == Dialect

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CfgDialect;

impl IrDialect for CfgDialect {
    fn name(&self) -> &'static str {
        "cfg"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("cfg.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            CfgOp::If.as_str(),
            CfgOp::Select.as_str(),
            CfgOp::Yield.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        CfgOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match CfgOp::parse(name) {
            Some(CfgOp::Yield)   => OpFlags::IS_TERMINATOR,
            Some(CfgOp::If)      => OpFlags::HAS_REGION,
            Some(CfgOp::Select)  => OpFlags::PURE,
            None                 => OpFlags::empty(),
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
        op: &IrOp,
        func: &crate::parser::ir::func::IrFunction,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op, func)
    }
}
