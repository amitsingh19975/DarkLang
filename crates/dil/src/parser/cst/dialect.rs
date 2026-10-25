//! What a dialect supplies to the CST parser.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::parser::{
    cst::parser::Parser,
    ir::dialect::dialect::{IrDialect, ParseContext},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub enum CstParserResult {
    /// Handled the tokens. Problems are reported through the parser and show up as `Error`
    /// nodes in the tree, so there is no separate failure result.
    Success,
    /// Not mine: let the generic handler deal with it. For an op this means "I do not know
    /// this op", and the core reports it with did-you-mean suggestions.
    Skip,
}

pub trait IrCstParser: IrDialect {
    /// The body of a dialect attribute (`#dialect.name<…>`, a bare builtin attribute) or a
    /// dialect type (`!dialect.name<…>`, a bare builtin type), after its name. `ctx` says
    /// which. Default: decline, and the core parses a generic `<…>` list.
    fn parse(&self, _p: &mut Parser, _name: &str, _ctx: ParseContext) -> CstParserResult {
        CstParserResult::Skip
    }

    /// The custom syntax of op `name`, after the name: everything up to (not including) a
    /// trailing `loc(...)`, which the core parses. Build it from the `Parser` helpers
    /// (`operands`, `colon_type`, `successor`, `region`, `opt_attr_dict`, ...).
    ///
    /// Return [`CstParserResult::Skip`] for a name this dialect does not know; the core then
    /// reports an unknown op and skips to the next statement. The generic form
    /// (`"dialect.op"(...)`) never reaches this method.
    fn parse_op(&self, _p: &mut Parser, _name: &str) -> CstParserResult {
        CstParserResult::Skip
    }

    /// `syntax:` help attached to every diagnostic inside op `name`'s syntax.
    fn op_syntax(&self, _name: &str) -> Option<fn() -> AnnotatedString> {
        None
    }
}
