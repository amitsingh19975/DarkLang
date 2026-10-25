//! The `scf` dialect — structured control flow.
//!
//! Structured control keeps its branches as *regions* rather than as edges in
//! the enclosing CFG, so the shape stays explicit until a later pass lowers it
//! down the ladder (`affine → scf → ctrl → vm`).
//!
//! ```text
//! %r = scf.if %c {
//!   ^t: ctrl.yield %a : !i32
//! } {
//!   ^e: ctrl.yield %b : !i32
//! }
//! ```
//!
//! The region terminator is the existing [`ctrl.yield`]: a yield is a yield, and
//! everything downstream keys on `OpFlags::YIELD` rather than an op name, so
//! there is no reason for `scf` to mint its own.
//!
//! Almost nothing here is new machinery. The op's result type is derived by
//! `type_inference`'s `infer_from_region_yield`, and `verify`'s `verify_yields`
//! already checks a yield's arity (E087) and types (E088) against the enclosing
//! op — both were written generically and were simply inert until an op like
//! this existed to trigger them. Regions default to [`RegionKind::SsaCfg`],
//! which is what structured branches want.
//!
//! Only `scf.if` exists so far. `scf.for` / `scf.while` need loop-carried values
//! and are a harder tier — see [`RegionExecution::Repeated`].
//!
//! [`RegionExecution::Repeated`]: crate::parser::dialect::RegionExecution::Repeated

use crate::parser::{
    cst::{
        dialect::{IrCstParser, Tail},
        grammar,
        parser::Parser,
    },
    dialect::{IrDialect, MatchRule, ParseContext, RegionExecution, RegionSemantics},
    ir::{module::Module, op::Op},
    op_flags::OpFlags,
};

#[derive(Debug, Default)]
pub struct ScfDialect;

impl IrDialect for ScfDialect {
    fn name(&self) -> &'static str {
        "scf"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("scf.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["scf.if"]
    }

    /// `scf.if` is not pure: whether it has effects depends entirely on what its
    /// regions contain, and nothing walks into them to find out. Claiming purity
    /// would let DCE erase a branch that stores.
    fn flags(&self, _name: &str) -> OpFlags {
        OpFlags::empty()
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_region_semantics(&self) -> Option<&dyn RegionSemantics> {
        Some(self)
    }
}

impl RegionSemantics for ScfDialect {
    /// Exactly one arm of a two-armed `scf.if` runs, and it runs where the op
    /// sits. That makes a definition entering the op visible to each arm, and a
    /// definition made inside an arm something the op can hand back — every arm
    /// yields a value for it, including arms that never touched it.
    ///
    /// A one-armed `scf.if` is only [`RegionExecution::Conditional`]: when the
    /// condition is false nothing runs, and there is no region to yield the
    /// unchanged definition from, so nothing can flow back out.
    fn region_execution(&self, op: &Op, _region: usize, module: &Module) -> RegionExecution {
        match module.get_string(op.op_name) {
            "scf.if" if op.regions.len() >= 2 => RegionExecution::ExclusiveAlternatives,
            "scf.if" => RegionExecution::Conditional,
            _ => RegionExecution::Unordered,
        }
    }
}

impl IrCstParser for ScfDialect {
    fn parse_op(&self, p: &mut Parser, op: &str, _ctx: ParseContext) -> bool {
        if op != "scf.if" {
            p.emit_unknown_op(op, p.op_name_tok(), self.name(), self.valid_ops());
            return false;
        }
        // `scf.if %cond { … } { … }` — the condition, then one region per arm.
        // `op_tail` loops over `{ … }` groups, so the else arm is optional.
        grammar::value_id(p);
        self.op_tail(p, Tail::TYPE_SIG | Tail::ATTR_DICT | Tail::REGIONS);
        true
    }
}
