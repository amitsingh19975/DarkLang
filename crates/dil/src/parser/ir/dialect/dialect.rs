use dark_lang_features::cpu::CpuArch;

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

    /// Inside as asm block
    AsmBody(CpuArch),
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
}
