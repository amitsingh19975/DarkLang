//! The `type` dialect: named, parametric types.
//!
//! ```text
//! type.def @pair<T: type> = tuple<T, T>
//! type.def @matrix<T: type, M: index, N: index> = tensor<MxNxT>
//! type.def @list<T: type> = tuple<T, @list<T>>         recursive: stays a nominal type
//! ```
//!
//! A `type.def` defines a symbol. `@pair<i32>` in type position is the body with the arguments
//! substituted (`tuple<i32, i32>`); nothing else is stored. Definitions may be used before they
//! are written. Recursive definitions are not expanded: `@list<i32>` stays `@list<i32>`.

use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

mod convert;
mod cst_parser;
mod dump;
pub mod guard;

#[derive(Debug, Default)]
pub struct TypeDialect;

impl IrDialect for TypeDialect {
    fn name(&self) -> &'static str {
        "type"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("type.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["type.def", "type.trait", "type.if", "type.yield"]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "type.def" | "type.trait" => OpFlags::SYMBOL | OpFlags::PURE,
            "type.yield" => OpFlags::TERMINATOR | OpFlags::YIELD,
            _ => OpFlags::empty(),
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_verifier(&self) -> Option<&dyn crate::parser::verify::DialectVerify> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        if let crate::parser::ir::dumper::DumpItem::Operation(op) = &item {
            match module.get_string(op.name) {
                "type.if" => return guard::dump(writer, ctx, module, op),
                "type.yield" => return guard::dump_yield(writer, ctx, module, op),
                _ => {}
            }
        }
        dump::dump(writer, ctx, module, item)
    }
}

impl crate::parser::ir::dialect::lsp::DialectLsp for TypeDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let doc = match op_name {
            "type.def" => "Defines a named (optionally generic) type symbol `@Name<Params...> = body`. Non-recursive definitions expand on substitution; recursive ones remain nominal.",
            "type.trait" => "Declares a reusable type constraint/trait symbol for generic parameters.",
            "type.if" => "Compile-time type-predicate guard inside a generic function, evaluated upon instantiation.",
            "type.yield" => "Yields values from a `type.if` arm.",
            _ => return None,
        };
        Some(doc.to_owned())
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{LspCompletionKind, push_matching_items};
        if (line_prefix.contains("type.def") || line_prefix.contains("func.func"))
            && line_prefix.contains('<')
            && !line_prefix.contains('>')
        {
            let before = line_prefix[..line_prefix.len() - token.len()].trim_end();
            if before.ends_with(':') {
                push_matching_items(
                    &[
                        ("type", "any type parameter"),
                        ("integer", "any integer type"),
                        ("float", "any floating-point type"),
                        ("numeric", "any integer or floating-point type"),
                        ("index", "compile-time index constant parameter"),
                        ("sized", "any type with known target size"),
                    ],
                    LspCompletionKind::Type,
                    token,
                    out,
                );
            }
        }
    }
}
