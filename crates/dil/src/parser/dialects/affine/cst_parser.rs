//! `affine.map<…>` and `affine.set<…>` attribute syntax.
//!
//! ```text
//! affine.map<(d0, d1)[s0] -> (d0 + s0, d1 floordiv 2)>
//! affine.set<(d0)[s0] : (d0 - 5 >= 0, s0 - d0 == 0)>
//! ```
//!
//! CST shape of the part after the name (`AttrDialect`):
//!
//! ```text
//! AttrDialect
//!   `<`
//!   ExprList `(` Name... `)`          dimension names
//!   ExprList `[` Name... `]`          symbol names, optional
//!   `->`  ExprList `(` expr... `)`    map results            (map)
//!   `:`   ExprList `(` constraint... `)`                     (set)
//!   `>`
//! ```
//!
//! Expressions use the generic `InfixOp` / `PrefixOp` / `Paren` / `Literal` / `Name` nodes. A
//! set constraint is an `InfixOp` whose operator is `>=`, `<=` or `= =` (the lexer has no
//! `==` token). Turning this into store ids is `elab.rs`; nothing here knows about the store.

use dark_lang_diagnostics::annotated_string::{
    AnnotatedString, AnnotatedStringBuilder, SyntaxScope,
};

use super::{AffineDialect, ops::Op};
use crate::{
    lexer::tokens::IrTokenKind::{self, *},
    parser::{
        cst::{
            dialect::{CstParserResult, IrCstParser},
            expr::{ExprGrammar, Infix, Prefix},
            marker::CompletedMarker,
            node::NodeKind,
            parser::{Parser, TokenSet},
        },
        ir::dialect::dialect::ParseContext,
    },
};

impl IrCstParser for AffineDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match name {
            // affine.apply #affine.map<…>(%dims)[%symbols]
            "affine.apply" => {
                p.attr_value_untyped();
                p.operands_in(LParen, RParen);
                if p.at(LBracket) {
                    p.operands_in(LBracket, RBracket);
                }
            }
            // affine.for %i = 0 to 10 [step 2] { … }     (bounds: integers or index values)
            "affine.for" => {
                p.value_def();
                p.expect(Eq);
                bound(p);
                p.expect_kw("to");
                bound(p);
                if p.opt_keyword("step") {
                    bound(p);
                }
                // loop-carried values, as `scf.for` has them
                if p.opt_keyword("iter_args") {
                    crate::parser::dialects::scf::parse_bindings(p);
                    p.opt_result_types();
                }
                p.region();
                p.opt_attributes();
            }
            // affine.yield
            "affine.yield" => {
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
            }
            _ => return super::more::parse(p, name).unwrap_or(CstParserResult::Skip),
        }
        CstParserResult::Success
    }

    fn parse(&self, p: &mut Parser, name: &str, ctx: ParseContext) -> CstParserResult {
        let Some(op) = Op::parse(name) else {
            return CstParserResult::Skip;
        };

        match ctx {
            ParseContext::AttrAlias | ParseContext::AttrValue => self.parse_attr(p, op),
            _ => CstParserResult::Skip,
        }
    }
}

impl AffineDialect {
    fn parse_attr(&self, p: &mut Parser, op: Op) -> CstParserResult {
        let help: fn() -> AnnotatedString = match op {
            Op::AfineMap => map_syntax,
            Op::AffineSet => set_syntax,
        };

        p.syntax_scope(help, |p| {
            let m = p.start();
            if p.expect(LAngle) {
                p.scope(TokenSet::EMPTY.with(RAngle), |p| {
                    signature(p);
                    match op {
                        Op::AfineMap => map_tail(p),
                        Op::AffineSet => set_tail(p),
                    }
                    // anything left before the closing `>` is junk
                    p.recover(TokenSet::EMPTY);
                });
                p.expect(RAngle);
            }
            m.complete(p, NodeKind::AttrDialect);
        });
        CstParserResult::Success
    }
}

/// `(d0, d1)` and the optional `[s0, s1]`.
fn signature(p: &mut Parser) {
    name_list(p, LParen, RParen);
    if p.at(LBracket) {
        name_list(p, LBracket, RBracket);
    }
}

fn name_list(p: &mut Parser, open: IrTokenKind, close: IrTokenKind) -> CompletedMarker {
    let m = p.start();
    if p.expect(open) {
        p.delimited(close, Some(Comma), |p| {
            if p.at(Identifier) {
                let n = p.start();
                p.bump(Identifier);
                n.complete(p, NodeKind::Name);
            } else {
                p.err_bump("a dimension or symbol name");
            }
        });
    }
    m.complete(p, NodeKind::ExprList)
}

/// `-> (e0, e1, ...)`
fn map_tail(p: &mut Parser) {
    p.expect(Arrow);
    paren_list(p, |p| {
        p.expr(&AffineExprGrammar);
    });
}

/// `: (e0 >= 0, e1 == 0, ...)`
fn set_tail(p: &mut Parser) {
    p.expect(Colon);
    paren_list(p, |p| {
        let m = p.start();
        p.expr(&AffineExprGrammar);
        comparison(p);
        p.expr(&AffineExprGrammar);
        m.complete(p, NodeKind::InfixOp);
    });
}

fn paren_list(p: &mut Parser, elem: impl FnMut(&mut Parser)) -> CompletedMarker {
    let m = p.start();
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), elem);
    }
    m.complete(p, NodeKind::ExprList)
}

/// `>=`, `<=`, or `==` (two `=` tokens).
fn comparison(p: &mut Parser) {
    if p.eat(RAngleEq) || p.eat(LAngleEq) {
        return;
    }
    if p.at(Eq) && p.nth_at(1, Eq) {
        p.bump_any();
        p.bump_any();
        return;
    }
    p.err_expected("`>=`, `<=` or `==`");
}

fn is_keyword(text: &str) -> bool {
    matches!(text, "floordiv" | "ceildiv" | "mod")
}

/// Operators, loosest to tightest: `+ -` (1), `* floordiv ceildiv mod` (2), unary `-` (3),
/// all left associative. Atoms are integers and names.
struct AffineExprGrammar;

impl ExprGrammar for AffineExprGrammar {
    fn infix(&self, p: &Parser) -> Option<Infix> {
        Some(match p.peek() {
            Plus | Minus => Infix::left(1, 1),
            Star => Infix::left(2, 1),
            Identifier if is_keyword(&p.cur_text()) => Infix::left(2, 1),
            _ => return None,
        })
    }

    fn prefix(&self, p: &Parser) -> Option<Prefix> {
        p.at(Minus).then(|| Prefix::new(3))
    }

    fn atom(&self, p: &mut Parser) -> Option<CompletedMarker> {
        let kind = match p.peek() {
            IntLiteral => NodeKind::Literal,
            Identifier if !is_keyword(&p.cur_text()) => NodeKind::Name,
            _ => return None,
        };
        let m = p.start();
        p.bump_any();
        Some(m.complete(p, kind))
    }

    fn stops(&self) -> TokenSet {
        TokenSet::new(&[Comma, RParen, RAngle])
    }

    fn what(&self) -> &'static str {
        "an affine expression"
    }
}

// MARK: Syntax help
//
// One labelled row per part, like the attribute-value list in the core grammar.

type Example = fn(SyntaxScope) -> SyntaxScope;

fn row(b: AnnotatedStringBuilder, label: &str, example: Example) -> AnnotatedStringBuilder {
    b.plain("\n  ")
        .emphasis(format!("{label:<13}"))
        .syntax(example)
}

/// `d0 + s0`-style operator reference shared by the map and set help.
fn operators(b: AnnotatedStringBuilder) -> AnnotatedStringBuilder {
    let b = row(b, "operators", |s| {
        s.plain("d0 ")
            .operator("+")
            .plain(" s0   d0 ")
            .operator("-")
            .plain(" 1   d0 ")
            .operator("*")
            .plain(" 2   ")
            .operator("-")
            .plain("d0")
    });
    row(b, "", |s| {
        s.plain("d0 ")
            .keyword("floordiv")
            .plain(" 4   d0 ")
            .keyword("ceildiv")
            .plain(" 4   d0 ")
            .keyword("mod")
            .plain(" 4")
    })
}

fn map_syntax() -> AnnotatedString {
    let b = AnnotatedString::builder().plain("syntax: ").syntax(|s| {
        s.attr("affine.map")
            .punct("<")
            .plain("(dims)[symbols]")
            .operator(" -> ")
            .plain("(results)")
            .punct(">")
    });
    let b = row(b, "example", |s| {
        s.attr("affine.map")
            .punct("<(")
            .plain("d0, d1")
            .punct(")[")
            .plain("s0")
            .punct("]")
            .operator(" -> ")
            .punct("(")
            .plain("d0 + s0, d1 ")
            .keyword("floordiv")
            .plain(" 2")
            .punct(")>")
    });
    let b = row(b, "dims", |s| {
        s.punct("(")
            .plain("d0, d1")
            .punct(")")
            .comment("  any names")
    });
    let b = row(b, "symbols", |s| {
        s.punct("[")
            .plain("s0")
            .punct("]")
            .comment("      optional")
    });
    let b = row(b, "results", |s| {
        s.punct("(")
            .plain("e0, e1")
            .punct(")")
            .comment("  one expression each")
    });
    operators(b).build()
}

fn set_syntax() -> AnnotatedString {
    let b = AnnotatedString::builder().plain("syntax: ").syntax(|s| {
        s.attr("affine.set")
            .punct("<")
            .plain("(dims)[symbols]")
            .operator(" : ")
            .plain("(constraints)")
            .punct(">")
    });
    let b = row(b, "example", |s| {
        s.attr("affine.set")
            .punct("<(")
            .plain("d0")
            .punct(")[")
            .plain("s0")
            .punct("]")
            .operator(" : ")
            .punct("(")
            .plain("d0 - 5 >= 0, s0 - d0 == 0")
            .punct(")>")
    });
    let b = row(b, "constraints", |s| {
        s.plain("expr ")
            .operator(">=")
            .plain(" expr   expr ")
            .operator("<=")
            .plain(" expr   expr ")
            .operator("==")
            .plain(" expr")
    });
    operators(b).build()
}

/// A loop bound: an integer literal or a value.
fn bound(p: &mut Parser) {
    if p.at(Percentage) {
        p.value_use();
    } else {
        p.attr_value_untyped();
    }
}
