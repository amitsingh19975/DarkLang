use crate::parser::ir::context::Context;

use super::match_rule::MatchRule;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParseContext {
    /// An op name: resolves the dialect whose `parse_op` owns the custom syntax
    OpBody,

    /// `#name = HERE`
    AttrAlias,

    /// { key = HERE }
    AttrValue,

    /// '!' + HERE
    TypeInner,
}

pub trait IrDialect: std::fmt::Debug + Send + Sync + 'static {
    fn name(&self) -> &'static str;
    fn match_rules(&self) -> &'static [MatchRule];

    /// This method tells the parser if the op can be handled by this
    /// dialect or not.
    fn matches(&self, op: &str, _ctx: ParseContext) -> bool {
        self.match_rules().iter().any(|rule| {
            rule.keys().iter().any(|k| match rule {
                MatchRule::Exact(_) | MatchRule::Exacts(_) => op == *k,
                MatchRule::Prefix(_) | MatchRule::Prefixes(_) => op.starts_with(k),
            })
        })
    }

    /// Properties of op `name` that the core needs without knowing the dialect: whether it
    /// owns a symbol table, is isolated from above, and so on. Applied to every op of the
    /// dialect, whichever syntax it is written in.
    fn op_flags(&self, _name: &str) -> crate::parser::ir::flags::OpFlags {
        crate::parser::ir::flags::OpFlags::empty()
    }

    /// What `op` is equal to, when its operands decide it: one of them (`x + 0` is `x`) or an integer constant
    /// (`x - x` is `0`). Only for an op with one result and no effect: `gvn` replaces the result. The dialect
    /// decides what an identity is, because it knows the semantics (`x * 1` is `x` for integers, not for a float
    /// that may be NaN).
    fn identity(&self, _m: &crate::parser::rewrite::Matchers<'_>, _op: crate::parser::ir::ids::OpId) -> Option<Identity> {
        None
    }

    /// All the valid ops this dialect can handle.
    fn valid_ops(&self) -> &'static [&'static str] {
        &[]
    }

    fn init_store(&self, _ctx: &Context) {}

    fn dump(
        &self,
        _writer: &mut crate::parser::ir::dumper::Writer<'_>,
        _ctx: &Context,
        _module: &crate::parser::ir::module::Module,
        _item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        None
    }

    fn as_cst_parser(&self) -> Option<&dyn crate::parser::cst::dialect::IrCstParser> {
        None
    }

    /// The part of the dialect that builds IR from the CST of its custom-syntax ops.
    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        None
    }

    /// How the dialect reports the symbols its ops refer to when they are not in attributes (see
    /// [`SymbolRefs`](crate::parser::ir::symbols::SymbolRefs)). Called by the symbol analysis once
    /// per op of the dialect.
    /// How the dialect checks its own ops once everything else has been checked and the target is
    /// settled (see [`DialectVerify`](crate::parser::verify::DialectVerify)).
    fn as_verifier(&self) -> Option<&dyn crate::parser::verify::DialectVerify> {
        None
    }

    /// The declarative description of an op of this dialect (see `parser::declarative`), if it has
    /// one: its operand constraints and how its result types follow from its operand types.
    fn op_spec(&self, _name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        None
    }

    /// The dialects this one can be lowered into, the one to prefer first; empty when it is not
    /// lowered (its ops are what a backend takes). The `lower` pass lowers every dialect that
    /// names one here, over and over, until no op of such a dialect is left: what `scf` lowers
    /// to may itself be lowered further.
    fn lowers_to(&self) -> &'static [&'static str] {
        &[]
    }

    /// The ops of a dialect that has a lowering which no lowering of it removes: a backend takes
    /// them (`memref.alloca` is a place in a frame, `memref.dim` reads a descriptor). The `lower`
    /// pass does not count them as left over.
    fn backend_ops(&self) -> &'static [&'static str] {
        &[]
    }

    /// Adds to `patterns` the rewrites that turn this dialect's ops into ops of dialect `to` (one
    /// of [`Self::lowers_to`]). Returns false when the dialect does not lower to `to`. Each
    /// pattern removes the op it is rooted at.
    fn lowering_patterns(
        &self,
        _to: &str,
        _patterns: &mut crate::parser::rewrite::PatternSet,
    ) -> bool {
        false
    }

    /// How the dialect checks the types of its ops, right after the structure is (see
    /// [`TypeVerify`](crate::parser::verify::TypeVerify)).
    fn as_type_verifier(&self) -> Option<&dyn crate::parser::verify::TypeVerify> {
        None
    }

    fn as_symbol_refs(&self) -> Option<&dyn crate::parser::ir::symbols::SymbolRefs> {
        None
    }
}

/// What an op with one result is equal to (see `IrDialect::identity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Identity {
    /// One of its operands.
    Operand(crate::parser::ir::ids::ValueId),
    /// This integer, in the type of the result (a boolean is 0 or 1).
    Int(i128),
}
