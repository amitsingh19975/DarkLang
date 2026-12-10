//! CST syntax of the builtin parametric types and attributes.
//!
//! ```text
//! tensor<4x?xf32>   tensor<*xf32>   memref<8x8xf32, #layout, 1>   vector<4xf32>
//! complex<f32>      tuple<i32, f32>      struct<x: f32, y: f32>      struct<reorder, a: i8, b: i32>      struct<[reorder, packed], a: i3>
//! dense<[1, 2, 3]> : tensor<3xi32>      dense_resource<"blob"> : T      sparse<…> : T
//! unit
//! ```
//!
//! Scalable dimensions are bracketed: `vector<[4]xf32>`, `vector<2x[4]xf32>`.
//!
//! A dimension list (`4x?xf32`) is lexed as separate, whitespace-free tokens (`4`, `x`, `?`,
//! `xf32`, or `4`, `x8xf32`, ...). It is kept as those original tokens in one `ShapeDims`
//! node, and the converter splits the text on `x`. The element type may begin inside the last
//! token (`x4xvector`), in which case its own `<…>` follows glued to it.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use super::BuiltinDialect;
use crate::{
    lexer::Tok::*,
    parser::{
        cst::{
            dialect::{CstParserResult, IrCstParser},
            marker::CompletedMarker,
            node::NodeKind,
            parser::Parser,
        },
        ir::dialect::dialect::ParseContext,
    },
};

impl IrCstParser for BuiltinDialect {
    fn parse(&self, p: &mut Parser, name: &str, ctx: ParseContext) -> CstParserResult {
        match ctx {
            ParseContext::TypeInner => match name {
                "tensor" | "memref" | "vector" | "array" => {
                    type_params(p, Params::Shaped);
                }
                "complex" => {
                    type_params(p, Params::Types);
                }
                // the layout words first, as a struct has them: `tuple<reorder, i32, i8>`
                "tuple" => {
                    type_params(p, Params::Tuple);
                }
                "struct" => {
                    type_params(p, Params::Fields);
                }
                "opaque" => {
                    type_params(p, Params::Strings);
                }
                _ => return CstParserResult::Skip,
            },
            ParseContext::AttrAlias | ParseContext::AttrValue => match name {
                "unit" => {}
                // `#loc0 = loc("f.dil":1:2)`: the keyword is consumed, the body is the core's
                "loc" => {
                    let m = p.start();
                    p.loc_rest();
                    m.complete(p, NodeKind::Loc);
                }
                // `array<i32: 1, 2>`: an element type, then the elements
                "array" => {
                    p.nested(|p| {
                        let m = p.start();
                        if p.expect(LAngle) {
                            p.ty();
                            if p.eat(Colon) {
                                p.delimited(RAngle, Some(Comma), |p| {
                                    p.attr_value();
                                });
                            } else {
                                p.expect(RAngle);
                            }
                        }
                        m.complete(p, NodeKind::AttrDialect)
                    });
                }
                // `distinct[0]<attr>`
                "distinct" => {
                    if p.expect(LBracket) {
                        let l = p.start();
                        if p.at(IntLiteral) {
                            p.bump_any();
                        } else {
                            p.err_bump("an integer");
                        }
                        l.complete(p, NodeKind::Literal);
                        p.expect(RBracket);
                    }
                    attr_params(p);
                }
                "opaque" => {
                    attr_params(p);
                }
                "dense" | "dense_resource" | "sparse" => {
                    attr_params(p);
                    if p.eat(Colon) {
                        p.ty();
                    }
                }
                _ => return CstParserResult::Skip,
            },
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        if let Some(spec) = super::specs::find(name) {
            return crate::parser::declarative::parse(p, spec);
        }
        match name {
            // module [@name] [attributes {...}] { ... }
            "module" => {
                if p.at(At) {
                    p.symbol_ref();
                }
                p.opt_attributes();
                p.region();
            }
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        match name {
            "module" => Some(module_syntax),
            _ => None,
        }
    }
}

fn module_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("module")
                .plain(" ")
                .global("@name")
                .plain(" ")
                .keyword("attributes")
                .punct(" { ... } { ... }")
        })
        .plain("\n  the name and the attributes are optional")
        .build()
}

fn attr_params(p: &mut Parser) {
    if p.at(LAngle) {
        p.attr_params();
    } else {
        p.err_expected("`<`");
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Params {
    /// `<dims x element, attribute, ...>`: the first element is a shape or a type.
    Shaped,
    /// `<type, type, ...>`
    Types,
    /// `<type, ...>` after optional layout words
    Tuple,
    /// `<name: type, ...>` after optional layout words
    Fields,
    /// `<"text", "text">`
    Strings,
}

/// `< ... >` of a builtin type, as a `TypeParams` node.
fn type_params(p: &mut Parser, kind: Params) -> CompletedMarker {
    p.nested(|p| {
        let m = p.start();
        if p.expect(LAngle) {
            let mut first = true;
            p.delimited(RAngle, Some(Comma), |p| match kind {
                Params::Tuple | Params::Fields if std::mem::take(&mut first) && at_layout_words(p) => {
                    layout_words(p);
                }
                Params::Types | Params::Tuple => {
                    p.ty();
                }
                Params::Strings => {
                    let n = p.start();
                    if p.at(StringLiteral) {
                        p.bump_any();
                    } else {
                        p.err_bump("a string");
                    }
                    n.complete(p, NodeKind::Name);
                }
                Params::Fields => {
                    let f = p.start();
                    let n = p.start();
                    // a name, or a position (a tuple's fields are `0`, `1`, …)
                    if p.at(Identifier) || p.at(IntLiteral) {
                        p.bump_any();
                    } else {
                        p.err_bump("a field name");
                    }
                    n.complete(p, NodeKind::Name);
                    if p.expect(Colon) {
                        p.ty();
                    }
                    f.complete(p, NodeKind::Field);
                }
                Params::Shaped if std::mem::take(&mut first) => {
                    shape_or_type(p);
                }
                Params::Shaped => {
                    p.attr_value();
                }
            });
        }
        m.complete(p, NodeKind::TypeParams)
    })
}

/// The words of a layout (`reorder`, `packed`): a list of them, or one followed by the end or a comma (a type alias may have the same name only
/// when it is not first).
fn at_layout_words(p: &mut Parser) -> bool {
    p.at(LBracket)
        || (p.at(Identifier) && matches!(&*p.nth_text(0), "reorder" | "packed") && (p.nth_at(1, Comma) || p.nth_at(1, RAngle)))
}

/// `reorder` or `[reorder, packed]`, as a `LayoutWords` node of `Name`s.
fn layout_words(p: &mut Parser) {
    let m = p.start();
    let word = |p: &mut Parser| {
        let n = p.start();
        if p.at(Identifier) {
            p.bump_any();
        } else {
            p.err_bump("a layout word (`reorder`, `packed`)");
        }
        n.complete(p, NodeKind::Name);
    };
    if p.eat(LBracket) {
        p.delimited(RBracket, Some(Comma), word);
    } else {
        word(p);
    }
    m.complete(p, NodeKind::LayoutWords);
}

/// A dimension list ending in the element type, or a plain element type (`tensor<f32>`).
fn shape_or_type(p: &mut Parser) -> CompletedMarker {
    if !matches!(p.peek(), IntLiteral | Question | Star | LBracket | Hash) {
        return p.ty();
    }

    let m = p.start();
    // the last name of the run is the element type's (`?xstruct`): its `<...>` is read its way
    let mut element = String::new();
    if p.at(Hash) {
        value_param(p);
    } else {
        p.bump_any();
    }
    // `[4]` marks a scalable dimension: `vector<[4]xf32>`, `vector<2x[4]xf32>`; `#gen.v<1>` is a value parameter
    while p.glued()
        && matches!(
            p.peek(),
            Identifier | IntLiteral | Question | Star | LBracket | RBracket | Hash
        )
    {
        if p.at(Hash) {
            value_param(p);
        } else {
            if p.at(Identifier) {
                element = p.nth_text(0).to_string();
            }
            p.bump_any();
        }
    }
    // a dialect element type ends the run: `2x!ns.name<…>`
    if p.at(Bang) && p.glued() {
        p.ty();
    }
    // the element type may carry parameters of its own: `x4xvector<4xf32>`
    if p.at(LAngle) && p.glued() {
        let kind = if element.ends_with("struct") {
            Params::Fields
        } else if element.ends_with("tuple") {
            Params::Tuple
        } else if element.ends_with("complex") {
            Params::Types
        } else {
            Params::Shaped
        };
        type_params(p, kind);
    }
    m.complete(p, NodeKind::ShapeDims)
}

/// `#gen.v<1>` (or `#gen.v<1: i32>`) as a dimension: its tokens, up to the `>` that closes it, stay in the dimension run.
fn value_param(p: &mut Parser) {
    p.bump(Hash);
    while p.glued() && matches!(p.peek(), Identifier | Dot) {
        p.bump_any();
    }
    if !(p.at(LAngle) && p.glued()) {
        return;
    }
    let mut depth = 0usize;
    while !p.at_eof() {
        match p.peek() {
            LAngle => depth += 1,
            RAngle => depth -= 1,
            _ => {}
        }
        p.bump_any();
        if depth == 0 {
            return;
        }
    }
}
