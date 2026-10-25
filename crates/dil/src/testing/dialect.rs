//! A tiny dialect with custom attribute/type syntax, to exercise the plugin hooks
//! (`IrCstParser`) without depending on a real dialect.
//!
//! | name           | context          | syntax                     |
//! |----------------|------------------|----------------------------|
//! | `test.pair`    | type (`!…`)      | `!test.pair(a, b)`         |
//! | `test.attr`    | attribute value  | `test.attr(1, 2)`          |
//! | `test.expr`    | attribute value  | `test.expr<a + b * c>`     |
//! | `test.exprs`   | attribute value  | `test.exprs<a + b, c>`     |
//! | `test.skip`    | any              | declines → generic parsing |
//!
//! Custom ops, one per helper family (generic form needs no dialect):
//!
//! | op                                             | helpers exercised                       |
//! |------------------------------------------------|-----------------------------------------|
//! | `%r = test.binary %a, %b {attr} : i32`         | `operands`, `opt_attr_dict`, `colon_type` |
//! | `%r = test.const 42 : i32`                     | `attr_value_untyped`, `colon_type`      |
//! | `%r = test.cmp slt, %a, %b : i32`              | keyword, `operands`                     |
//! | `%r = test.load %m[%i, %j] : memref<4x4xf32>`  | `value_use`, `operands_in`              |
//! | `test.br ^bb1(%x : i32)`                       | `successor`                             |
//! | `test.cond_br %c, ^t(%a : i32), ^f`            | `successor` list                        |
//! | `test.func private @f(%a: i32) -> i32 attributes {x} { … }` | `visibility`, `param_list`, … |
//! | `test.for %i = %lb to %ub step %s { … }`       | `value_def`, `opt_keyword`, `region`    |
//! | `%r = test.call @f(%a) : (i32) -> i32`         | `symbol_ref`, `operands_in`             |
//! | `test.ret %x : i32`, `test.noop`               | optional parts                          |
//! | `test.scope {attrs} { … }`                     | `opt_attr_dict` before a region         |
//!
//! Everything else under `test.` also declines.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::tokens::IrTokenKind::{self, *},
    parser::{
        cst::{
            dialect::{CstParserResult, IrCstParser},
            expr::{ExprGrammar, Infix, Postfix, Prefix},
            marker::CompletedMarker,
            node::NodeKind,
            parser::{Parser, TokenSet},
        },
        ir::dialect::{
            dialect::{IrDialect, ParseContext},
            match_rule::MatchRule,
        },
    },
};

#[derive(Debug, Default)]
pub struct TestDialect;

impl IrDialect for TestDialect {
    fn name(&self) -> &'static str {
        "test"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("test.")]
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "test.binary",
            "test.const",
            "test.cmp",
            "test.load",
            "test.br",
            "test.cond_br",
            "test.func",
            "test.for",
            "test.call",
            "test.ret",
            "test.noop",
            "test.scope",
        ]
    }
}

impl IrCstParser for TestDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match name {
            "test.binary" => {
                p.operands();
                p.opt_attr_dict();
                p.colon_type();
            }
            "test.const" => {
                p.attr_value_untyped();
                p.colon_type();
            }
            "test.cmp" => {
                p.expect(Identifier); // predicate
                p.expect(Comma);
                p.operands();
                p.colon_type();
            }
            "test.load" => {
                p.value_use();
                p.operands_in(LBracket, RBracket);
                p.colon_type();
            }
            "test.br" => {
                p.successor();
            }
            "test.cond_br" => {
                p.value_use();
                p.expect(Comma);
                p.successor();
                p.expect(Comma);
                p.successor();
            }
            "test.func" => {
                p.visibility();
                p.symbol_ref();
                p.param_list();
                p.opt_result_types();
                p.opt_attributes();
                p.region();
            }
            "test.for" => {
                p.value_def();
                p.expect(Eq);
                p.value_use();
                p.expect_kw("to");
                p.value_use();
                if p.opt_keyword("step") {
                    p.value_use();
                }
                p.region();
            }
            "test.call" => {
                p.symbol_ref();
                p.operands_in(LParen, RParen);
                p.colon_type();
            }
            "test.ret" => {
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
            }
            "test.noop" => {}
            // test.scope [{attrs} | #{attrs}] { region }
            "test.scope" => {
                p.opt_attr_dict();
                p.region();
            }
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        (name == "test.binary").then_some(binary_syntax as fn() -> AnnotatedString)
    }

    fn parse(&self, p: &mut Parser, name: &str, ctx: ParseContext) -> CstParserResult {
        match (name, ctx) {
            ("test.pair", ParseContext::TypeInner) => {
                // identifiers
                parenthesized(p, |p| {
                    let n = p.start();
                    p.expect(Identifier);
                    n.complete(p, NodeKind::Name);
                });
                CstParserResult::Success
            }
            ("test.attr", ParseContext::AttrAlias | ParseContext::AttrValue) => {
                // literals
                parenthesized(p, |p| {
                    let l = p.start();
                    p.expect(IntLiteral);
                    l.complete(p, NodeKind::Literal);
                });
                CstParserResult::Success
            }
            ("test.expr", ParseContext::AttrAlias | ParseContext::AttrValue) => {
                // `<` expr `>`
                let m = p.start();
                if p.expect(LAngle) {
                    p.scope(TokenSet::EMPTY.with(RAngle), |p| {
                        p.expr(&ToyExpr);
                        p.recover(TokenSet::EMPTY);
                    });
                    p.expect(RAngle);
                }
                m.complete(p, NodeKind::AttrDialect);
                CstParserResult::Success
            }
            ("test.exprs", ParseContext::AttrAlias | ParseContext::AttrValue) => {
                // `<` expr, expr, ... `>`
                let m = p.start();
                if p.expect(LAngle) {
                    p.delimited(RAngle, Some(Comma), |p| {
                        p.expr(&ToyExpr);
                    });
                }
                m.complete(p, NodeKind::AttrDialect);
                CstParserResult::Success
            }
            _ => CstParserResult::Skip,
        }
    }
}

/// Exercises every feature of the Pratt driver:
///
/// | level | operators                         |
/// |-------|-----------------------------------|
/// | 1     | `+ -`            left             |
/// | 2     | `* /`            left             |
/// | 3     | prefix `-`                        |
/// | 4     | `^`              right            |
/// | 5     | postfix `!` and `[ expr ]`        |
///
/// Stops at `,` and `>`. Atoms: integers and names.
pub struct ToyExpr;

impl ExprGrammar for ToyExpr {
    fn infix(&self, p: &Parser) -> Option<Infix> {
        Some(match p.peek() {
            Plus | Minus => Infix::left(1, 1),
            Star | Divide => Infix::left(2, 1),
            Caret => Infix::right(4, 1),
            _ => return None,
        })
    }

    fn prefix(&self, p: &Parser) -> Option<Prefix> {
        p.at(Minus).then(|| Prefix::new(3))
    }

    fn postfix(&self, p: &Parser) -> Option<Postfix> {
        (p.at(Bang) || p.at(LBracket)).then(|| Postfix::new(5, 1))
    }

    fn postfix_rest(&self, p: &mut Parser, op: IrTokenKind) {
        // `a[ index ]`: the driver consumed `[`; `!` has no tail
        if op == LBracket {
            p.scope(TokenSet::EMPTY.with(RBracket), |p| {
                p.expr(&ToyExpr);
            });
            p.expect(RBracket);
        }
    }

    fn atom(&self, p: &mut Parser) -> Option<CompletedMarker> {
        let kind = match p.peek() {
            IntLiteral => NodeKind::Literal,
            Identifier => NodeKind::Name,
            _ => return None,
        };
        let m = p.start();
        p.bump_any();
        Some(m.complete(p, kind))
    }

    fn stops(&self) -> TokenSet {
        TokenSet::new(&[Comma, RAngle])
    }
}

/// `( elem, elem, ... )` as one `AttrDialect` node.
fn parenthesized(p: &mut Parser, elem: impl FnMut(&mut Parser)) {
    let m = p.start();
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), elem);
    }
    m.complete(p, NodeKind::AttrDialect);
}

fn binary_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.op("test.binary")
                .plain(" ")
                .value("%a")
                .punct(", ")
                .value("%b")
                .punct(" : ")
                .ty("type")
        })
        .build()
}
