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

    fn as_symbol_refs(&self) -> Option<&dyn crate::parser::ir::symbols::SymbolRefs> {
        None
    }
}
