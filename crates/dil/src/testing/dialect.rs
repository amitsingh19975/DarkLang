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

    fn as_converter(&self) -> Option<&dyn IrConverter> {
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
            "test.gfunc",
            "test.gcall",
            "test.typedef",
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
            // test.gfunc @f<T: integer, N: index>(%a: i32) -> i32 { … }
            "test.gfunc" => {
                p.symbol_ref();
                if p.at(LAngle) {
                    p.generic_header();
                }
                p.param_list();
                p.opt_result_types();
                p.region();
            }
            // %r = test.gcall @f<i32, 16>(%a) : (i32) -> i32
            "test.gcall" => {
                p.symbol_ref();
                if p.at(LAngle) {
                    p.generic_args();
                }
                p.operands_in(LParen, RParen);
                p.colon_type();
            }
            // test.typedef @matrix<T: type, M: index> = tensor<MxT>
            "test.typedef" => {
                p.symbol_ref();
                if p.at(LAngle) {
                    p.generic_header();
                }
                p.expect(Eq);
                p.ty();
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

// MARK: Conversion

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    ir::{op::RegionKind, types::Type},
};

impl IrConverter for TestDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match name {
            // %r = test.binary %a, %b {attrs} : i32
            "test.binary" => {
                let Some(ty) = cx.colon_type() else {
                    return ConvertResult::Success;
                };
                if let Some(list) = cx.find(NodeKind::OperandList) {
                    cx.operands(list, Some(ty));
                }
                if let Some(dict) = cx.find(NodeKind::AttrDict) {
                    cx.attrs_from(dict);
                }
                cx.results(&[ty]);
            }
            // %r = test.const 42 : i32
            "test.const" => {
                let Some(ty) = cx.colon_type() else {
                    return ConvertResult::Success;
                };
                if let Some(value) = cx.find(NodeKind::AttrValue) {
                    let value = cx.attr(value);
                    let typed = cx.typed_attr(value, ty);
                    cx.set_attr("value", typed);
                }
                cx.results(&[ty]);
            }
            // %r = test.cmp slt, %a, %b : i32   (the result is an i1)
            "test.cmp" => {
                let Some(ty) = cx.colon_type() else {
                    return ConvertResult::Success;
                };
                if let Some(&pred) = cx.tokens().first() {
                    let text = cx.token_text(pred);
                    let pred = cx.str_attr(&text);
                    cx.set_attr("predicate", pred);
                }
                if let Some(list) = cx.find(NodeKind::OperandList) {
                    cx.operands(list, Some(ty));
                }
                let i1 = cx.intern_type(Type::Integer(1));
                cx.results(&[i1]);
            }
            // %r = test.load %m[%i, %j] : memref<4x4xf32>   (indices are `index`)
            "test.load" => {
                let Some(mem) = cx.colon_type() else {
                    return ConvertResult::Success;
                };
                let elem = match cx.type_of(mem) {
                    Some(Type::Memref { elem, .. }) => elem,
                    _ => {
                        let at = cx.at();
                        cx.error(
                            at,
                            dark_lang_diagnostics::errors::diganostic_error::OperandTypeMismatch::diag(
                                "the operand",
                                "test.load",
                                "memref<…>",
                                "a non-memref type",
                            ),
                        );
                        return ConvertResult::Success;
                    }
                };
                if let Some(base) = cx.find(NodeKind::ValueUse) {
                    cx.operand(base, Some(mem));
                }
                let index = cx.intern_type(Type::Index);
                if let Some(list) = cx.find(NodeKind::OperandList) {
                    cx.operands(list, Some(index));
                }
                cx.results(&[elem]);
            }
            // test.br ^bb1(%x : i32)
            "test.br" => {
                for s in cx.find_all(NodeKind::Successor) {
                    cx.successor(s);
                }
            }
            // test.cond_br %c, ^t(%a : i32), ^f
            "test.cond_br" => {
                let i1 = cx.intern_type(Type::Integer(1));
                if let Some(cond) = cx.find(NodeKind::ValueUse) {
                    cx.operand(cond, Some(i1));
                }
                for s in cx.find_all(NodeKind::Successor) {
                    cx.successor(s);
                }
            }
            // %r = test.call @f(%a) : (i32) -> i32
            "test.call" => {
                let sig = cx
                    .find(NodeKind::TypeSign)
                    .and_then(|s| cx.children(s).first().copied())
                    .map(|f| cx.ty(f))
                    .and_then(|t| cx.type_of(t));
                let (inputs, outputs) = match sig {
                    Some(Type::Func(sig)) => (sig.inputs.to_vec(), sig.outputs.to_vec()),
                    _ => (Vec::new(), Vec::new()),
                };
                if let Some(callee) = cx.find(NodeKind::SymboldRef) {
                    let callee = cx.attr(callee);
                    cx.set_attr("callee", callee);
                }
                if let Some(list) = cx.find(NodeKind::OperandList) {
                    for (i, u) in cx.children(list).into_iter().enumerate() {
                        if cx.kind(u) == NodeKind::ValueUse {
                            cx.operand(u, inputs.get(i).copied());
                        }
                    }
                }
                cx.results(&outputs);
            }
            // test.ret %x : i32
            "test.ret" => {
                let tys = cx.colon_types();
                if let Some(list) = cx.find(NodeKind::OperandList) {
                    for (i, u) in cx.children(list).into_iter().enumerate() {
                        if cx.kind(u) == NodeKind::ValueUse {
                            cx.operand(u, tys.get(i).copied());
                        }
                    }
                }
            }
            "test.noop" => {}
            // test.scope {attrs} { … }
            "test.scope" => {
                if let Some(dict) = cx.find(NodeKind::AttrDict) {
                    cx.attrs_from(dict);
                }
                if let Some(region) = cx.find(NodeKind::Region) {
                    cx.region(region);
                }
            }
            // test.for %i = %lb to %ub [step %s] { … }   (%i is an `index` block argument)
            "test.for" => {
                let index = cx.intern_type(Type::Index);
                let uses = cx.find_all(NodeKind::ValueUse);
                for u in uses {
                    cx.operand(u, Some(index));
                }
                let var = cx
                    .find(NodeKind::ValueDef)
                    .map(|d| {
                        cx.tokens_of(d)
                            .iter()
                            .skip(1)
                            .map(|&t| cx.token_text(t))
                            .collect::<String>()
                    })
                    .unwrap_or_default();
                if let Some(region) = cx.find(NodeKind::Region) {
                    cx.region_with(region, RegionKind::SsaCfg, &[(var, index)]);
                }
            }
            _ => return ConvertResult::Skip,
        }
        ConvertResult::Success
    }
}
