//! Operations, regions and blocks, in MLIR's two syntaxes.
//!
//! **Generic form**, parsed entirely here and needing no dialect:
//!
//! ```text
//! %r:2 = "dialect.op"(%a, %b) [^bb1(%x : i32), ^bb2] <{prop = 1}> ({ ... }) {attr = 2} : (i32, i32) -> (i32, f32) loc(...)
//! ```
//!
//! **Custom form**: the core parses the result list and the dotted name, then hands over to
//! the owning dialect's `IrCstParser::parse_op`, which consumes everything up to (not
//! including) a trailing `loc(...)`. Dialects compose their syntax from the helpers at the
//! bottom of this file, the counterpart of MLIR's `OpAsmParser`:
//!
//! ```ignore
//! fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
//!     match name {
//!         // %c = test.cmp slt, %a, %b : i32
//!         "test.cmp" => {
//!             p.expect(Identifier);     // predicate keyword
//!             p.expect(Comma);
//!             p.operands();             // %a, %b
//!             p.opt_attr_dict();
//!             p.colon_type();
//!         }
//!         _ => return CstParserResult::Skip, // unknown op: the core reports it
//!     }
//!     CstParserResult::Success
//! }
//! ```
//!
//! There is no `;` and no newline rule. An op ends where its parser stops, and the next token
//! begins the next statement, exactly as in MLIR. Error recovery uses a *statement start*
//! predicate (`at_statement_start`) so a broken op never swallows the following one.

use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::annotated_string::{
    AnnotatedString, AnnotatedStringBuilder, SyntaxScope,
};

use crate::{
    lexer::tokens::IrTokenKind::{self, *},
    parser::{
        cst::{
            dialect::CstParserResult,
            grammar::{parse_attr_dict, parse_op_name, parse_symbol_ref, parse_type},
            marker::CompletedMarker,
            node::{NodeKind, OpInfo, OpKind},
            parser::{Parser, TokenSet},
        },
        ir::{dialect::dialect::ParseContext, loc::TokenSpan},
    },
};

// MARK: Statement starts

/// `%a =`, `%a, %b =` or `%r:2 =` starting `at` tokens ahead: told apart from an operand list
/// (`%a, %b : i32`) by the `=` that ends it.
fn result_list_at(p: &Parser, at: usize) -> bool {
    let mut i = at;
    loop {
        if !p.nth_at(i, Percentage) || !matches!(p.nth(i + 1), Identifier | IntLiteral) {
            return false;
        }
        i += 2;
        while p.nth_at(i, Dot) && matches!(p.nth(i + 1), Identifier | IntLiteral) {
            i += 2;
        }
        if p.nth_at(i, Colon) && p.nth_at(i + 1, IntLiteral) {
            i += 2;
        }
        if p.nth_at(i, Comma) {
            i += 1;
            continue;
        }
        return p.nth_at(i, Eq);
    }
}

/// `"dialect.op"(`
fn generic_name_at(p: &Parser, at: usize) -> bool {
    p.nth_at(at, StringLiteral) && p.nth_at(at + 1, LParen)
}

/// `dialect.op`, or the builtin `module`.
fn custom_name_at(p: &Parser, at: usize) -> bool {
    p.nth_at(at, Identifier)
        && ((p.nth_at(at + 1, Dot) && p.nth_at(at + 2, Identifier))
            || p.buf
                .get_token_text(TokenIndex::new(p.pos().value() + at as i32))
                == "module")
}

/// An operation starts `at` tokens ahead.
fn op_start_at(p: &Parser, at: usize) -> bool {
    result_list_at(p, at) || generic_name_at(p, at) || custom_name_at(p, at)
}

/// `^name:` or `^name(%a: i32, ...):` starting `at` tokens ahead. A `^` anywhere else is a
/// successor reference.
fn block_label_at(p: &Parser, at: usize) -> bool {
    if !p.nth_at(at, Caret) || !matches!(p.nth(at + 1), Identifier | IntLiteral) {
        return false;
    }
    if p.nth_at(at + 2, LParen) {
        let open = TokenIndex::new(p.pos().value() + at as i32 + 2);
        let close = p.buf.get_matched_closing_token(open);
        return close.is_valid() && p.buf.get_kind(TokenIndex::new(close.value() + 1)) == Colon;
    }
    p.nth_at(at + 2, Colon)
}

/// An operation starts here.
pub(super) fn at_op_start(p: &Parser) -> bool {
    op_start_at(p, 0)
}

fn at_generic_name(p: &Parser) -> bool {
    generic_name_at(p, 0)
}

/// `^name:` or `^name(%a: i32, ...):`.
pub(super) fn at_block_label(p: &Parser) -> bool {
    block_label_at(p, 0)
}

/// Where error recovery may resume: an op, or a block label. The `}` that ends a region is
/// in the recovery set of the region itself.
pub(super) fn at_statement_start(p: &Parser) -> bool {
    at_op_start(p) || at_block_label(p)
}

/// What a `{` at the cursor opens, decided by looking inside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BraceKind {
    /// An attribute dictionary: `{ key = value, flag }`, a key (name, string or literal)
    /// followed by `=`, `,` or `}`.
    Attrs,
    /// A region: the first thing inside is a block label or an operation.
    Region,
    /// `{}`: nothing inside says which. Ops that take both read it as an empty region; write
    /// `#{}` for an empty dictionary.
    Empty,
}

/// Tell an attribute dictionary from a region. MLIR needs an `attributes` keyword for this; here
/// the contents decide, and `#{ … }` is always a dictionary.
///
/// One case cannot be decided: a lone dotted name, `{ llvm.noinline }`, is also an op with no
/// operands. The region reading wins; spell the dictionary `#{ llvm.noinline }`.
pub(super) fn brace_kind(p: &Parser) -> BraceKind {
    debug_assert!(p.at(LBrace));
    if block_label_at(p, 1) {
        return BraceKind::Region;
    }
    if p.nth_at(1, RBrace) {
        return BraceKind::Empty;
    }

    // a key: `name`, `a.b.c`, a string, or a literal
    let mut end = 1;
    let key = match p.nth(1) {
        Identifier => {
            while p.nth_at(end + 1, Dot) && matches!(p.nth(end + 2), Identifier | IntLiteral) {
                end += 2;
            }
            true
        }
        StringLiteral | IntLiteral | FloatLiteral | CharLiteral | TrueBoolLiteral
        | FalseBoolLiteral => true,
        _ => false,
    };
    if key {
        match p.nth(end + 1) {
            Eq | Comma => return BraceKind::Attrs,
            // `{ flag }` is a unit attribute, but `{ dialect.op }` is an op
            RBrace if end == 1 && !op_start_at(p, 1) => return BraceKind::Attrs,
            _ => {}
        }
    }
    BraceKind::Region
}

// MARK: Operations

/// One operation. Always completes an `Op` node and consumes at least one token.
pub(super) fn parse_op(p: &mut Parser) -> CompletedMarker {
    p.syntax_scope(op_syntax, op_inner)
}

fn op_inner(p: &mut Parser) -> CompletedMarker {
    let m = p.start();

    if p.at(Percentage) {
        result_list(p);
    }

    let op = if at_generic_name(p) {
        generic_op(p)
    } else if p.at(Identifier) {
        custom_op(p)
    } else {
        p.err_skip("an operation name", TokenSet::EMPTY);
        None
    };

    if p.at(Tilde) {
        capture_tag(p);
    }
    if at_loc(p) {
        parse_trailing_loc(p);
    }

    match op {
        Some(info) => m.complete_op(p, NodeKind::Op, info),
        None => m.complete(p, NodeKind::Error),
    }
}

/// `%a, %b =` or `%r:2 =`
fn result_list(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.scope(TokenSet::EMPTY.with(Eq), |p| {
        loop {
            value_def(p, true);
            if !p.eat(Comma) {
                break;
            }
        }
    });
    p.expect(Eq);
    m.complete(p, NodeKind::ResultBindList)
}

/// `"dialect.op"(operands) [successors] <{properties}> ({regions}) {attributes} : fn-type`
fn generic_op(p: &mut Parser) -> Option<OpInfo> {
    let name = p.cur_text().trim_matches('"').to_owned();
    let name_tok = p.pos();
    let n = p.start();
    p.bump(StringLiteral);
    n.complete(p, NodeKind::Name);

    let kind = {
        let (owner, id) = p.resolve_dialect(&name, ParseContext::OpBody);
        let interned = p.intern_op_name(&name);
        match owner {
            // an unregistered dialect is fine in the generic form: nothing needs its syntax
            Some(_) => OpKind::Known {
                name: interned,
                dialect: id,
            },
            None => OpKind::Unknown(interned),
        }
    };

    p.syntax_scope(generic_op_syntax, |p| {
        operand_list_in(p, LParen, RParen);

        if p.at(LBracket) {
            successor_list(p);
        }
        if p.at(LAngle) && p.nth_at(1, LBrace) {
            properties(p);
        }
        if p.at(LParen) && p.nth_at(1, LBrace) {
            region_list(p);
        }
        if p.at(LBrace) {
            parse_attr_dict(p);
        }

        let sig = p.start();
        if p.expect(Colon) {
            parse_type(p);
        }
        sig.complete(p, NodeKind::TypeSign);
    });

    Some(OpInfo {
        kind,
        name: TokenSpan::from_toks(name_tok, name_tok),
    })
}

/// `dialect.op ...`: the dialect parses the rest.
fn custom_op(p: &mut Parser) -> Option<OpInfo> {
    let name_tok = p.pos();
    let n = p.start();
    let name = parse_op_name(p);
    n.complete(p, NodeKind::Name);
    let name = name?;
    let name: &str = &name;
    let name_span = TokenSpan::from_toks(name_tok, TokenIndex::new(p.pos().value() - 1));

    let interned = p.intern_op_name(name);
    let (owner, id) = p.resolve_dialect(name, ParseContext::OpBody);

    let parsed = owner.as_ref().and_then(|d| {
        let cp = d.as_cst_parser()?;
        let result = match cp.op_syntax(name) {
            Some(help) => p.syntax_scope(help, |p| cp.parse_op(p, name)),
            None => cp.parse_op(p, name),
        };
        Some(result)
    });

    let kind = match parsed {
        Some(CstParserResult::Success) => OpKind::Known {
            name: interned,
            dialect: id,
        },
        _ => {
            unknown_op(
                p,
                name,
                name_tok,
                owner.as_ref().map(|d| (d.name(), d.valid_ops())),
            );
            // the dialect did not parse the body: skip to the next statement
            p.recover(TokenSet::EMPTY);
            OpKind::Unknown(interned)
        }
    };
    Some(OpInfo {
        kind,
        name: name_span,
    })
}

/// Report an op nobody parses, with did-you-mean candidates from the registries.
fn unknown_op(
    p: &mut Parser,
    name: &str,
    name_tok: TokenIndex,
    owner: Option<(&'static str, &'static [&'static str])>,
) {
    let dialect = owner
        .map(|(n, _)| n)
        .unwrap_or_else(|| name.split('.').next().unwrap_or(name));
    let mut candidates: Vec<String> = match owner {
        Some((_, ops)) => ops.iter().map(|s| (*s).to_owned()).collect(),
        None => {
            let mut c = p.registry.suggest(name, 6);
            c.extend(p.ctx.registry.read().suggest(name, 6));
            c
        }
    };
    candidates.dedup();
    let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
    p.emit_unknown_op(name, name_tok, dialect, &refs);
}

// MARK: Values and blocks

/// The part after `%`: a name or a number, with glued `.` continuations (`%arg0.1`).
fn value_name(p: &mut Parser) {
    if !matches!(p.peek(), Identifier | IntLiteral) {
        p.err_expected("a value name");
        return;
    }
    p.bump_any();
    while p.at(Dot) && p.glued() && matches!(p.nth(1), Identifier | IntLiteral) && p.glued_nth(1) {
        p.bump_any();
        p.bump_any();
    }
}

/// `%a`, `%0`, `%r#1`
fn value_use(p: &mut Parser) -> CompletedMarker {
    if !p.at(Percentage) {
        return p.err_node("a value (`%name`)");
    }
    let m = p.start();
    p.bump(Percentage);
    value_name(p);
    // member of a result group; the `#` must touch both neighbours
    if p.at(Hash) && p.glued() && p.nth_at(1, IntLiteral) && p.glued_nth(1) {
        p.bump(Hash);
        p.bump(IntLiteral);
    }
    m.complete(p, NodeKind::ValueUse)
}

/// `%a`, or `%r:2` when `group` (a result list) allows a result count.
fn value_def(p: &mut Parser, group: bool) -> CompletedMarker {
    if !p.at(Percentage) {
        return p.err_node("a value (`%name`)");
    }
    let m = p.start();
    p.bump(Percentage);
    value_name(p);
    if group && p.at(Colon) && p.nth_at(1, IntLiteral) {
        p.bump(Colon);
        p.bump(IntLiteral);
    }
    m.complete(p, NodeKind::ValueDef)
}

/// `^name`
fn block_name(p: &mut Parser, kind: NodeKind) -> CompletedMarker {
    let m = p.start();
    if p.expect(Caret) {
        if matches!(p.peek(), Identifier | IntLiteral) {
            p.bump_any();
        } else {
            p.err_expected("a block name");
        }
    }
    m.complete(p, kind)
}

/// `^bb1`, `^bb1(%x, %y)`, or with types, `^bb1(%x, %y : i32, i64)`
fn successor(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    block_name(p, NodeKind::BlockRef);
    if p.at(LParen) {
        p.bump(LParen);
        p.scope(TokenSet::EMPTY.with(RParen), |p| {
            if !p.at(RParen) {
                operands(p);
                // the types repeat what the operands already say, so they are optional
                if p.eat(Colon) {
                    types(p);
                }
            }
        });
        p.expect(RParen);
    }
    m.complete(p, NodeKind::Successor)
}

fn successor_list(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.bump(LBracket);
    p.delimited(RBracket, Some(Comma), |p| {
        successor(p);
    });
    m.complete(p, NodeKind::SuccessorList)
}

/// `<{ key = value }>`
fn properties(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.bump(LAngle);
    parse_attr_dict(p);
    p.expect(RAngle);
    m.complete(p, NodeKind::Properties)
}

/// `({ ... }, { ... })`
fn region_list(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.bump(LParen);
    p.delimited(RParen, Some(Comma), |p| {
        parse_region(p);
    });
    m.complete(p, NodeKind::RegionList)
}

// MARK: Lists

/// `%a, %b, ...`: zero or more value uses, as an `OperandList`. Stops at the first token
/// that is not a comma after a use.
fn operands(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    if p.at(Percentage) {
        loop {
            value_use(p);
            if !p.eat(Comma) {
                break;
            }
        }
    }
    m.complete(p, NodeKind::OperandList)
}

/// `( %a, %b )` or `[ %i, %j ]`
fn operand_list_in(p: &mut Parser, open: IrTokenKind, close: IrTokenKind) -> CompletedMarker {
    let m = p.start();
    if p.expect(open) {
        p.delimited(close, Some(Comma), |p| {
            value_use(p);
        });
    }
    m.complete(p, NodeKind::OperandList)
}

/// `i32, f32, ...`: one or more types, as an `ExprList`.
fn types(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    loop {
        parse_type(p);
        if !p.eat(Comma) {
            break;
        }
    }
    m.complete(p, NodeKind::ExprList)
}

// MARK: Regions and blocks

/// `{ block* }`. The first block's label is optional.
pub(super) fn parse_region(p: &mut Parser) -> CompletedMarker {
    if !p.at(LBrace) {
        return p.err_node("a region (`{ ... }`)");
    }
    p.nested(|p| p.syntax_scope(region_syntax, region_inner))
}

fn region_inner(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.bump(LBrace);
    p.scope(TokenSet::EMPTY.with(RBrace), |p| {
        p.with_statement_start(at_statement_start, |p| {
            p.repeat(
                |p| p.at(RBrace),
                |p| {
                    block(p);
                },
            );
        });
    });
    p.expect(RBrace);
    m.complete(p, NodeKind::Region)
}

/// `^bb0(%a: i32, %b: f32): ops...`, or just ops for an unlabelled entry block.
fn block(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    if p.at(Caret) {
        block_name(p, NodeKind::BlockLabel);
        if p.at(LParen) {
            block_args(p);
        }
        p.expect(Colon);
    }
    p.repeat(
        |p| p.at(RBrace) || at_block_label(p),
        |p| {
            if !p.try_splice() {
                statement(p)
            }
        },
    );
    m.complete(p, NodeKind::Block)
}

/// `(%a: i32, %b: f32 loc(...))`
fn block_args(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.bump(LParen);
    p.delimited(RParen, Some(Comma), |p| {
        let a = p.start();
        value_def(p, false);
        if p.expect(Colon) {
            parse_type(p);
        }
        if at_loc(p) {
            parse_trailing_loc(p);
        }
        a.complete(p, NodeKind::BlockArg);
    });
    m.complete(p, NodeKind::BlockArgList)
}

/// A chunk of the statements of a block, parsed on its own (see `parallel`); see
/// [`grammar::parse_items_chunk`](super::grammar).
pub(super) fn parse_statements_chunk(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.with_statement_start(at_statement_start, |p| {
        p.repeat(|_| false, |p| statement(p));
    });
    m.complete(p, NodeKind::Module)
}

/// A statement inside a block (or at module level): an op, a stray `;`, or junk.
pub(super) fn statement(p: &mut Parser) {
    if p.at(Semi) {
        p.bump_any();
    } else if at_op_start(p) {
        parse_op(p);
    } else {
        p.err_skip("an operation", TokenSet::EMPTY);
    }
}

// MARK: Locations

fn at_loc(p: &Parser) -> bool {
    p.at(Identifier) && p.nth_at(1, LParen) && p.cur_ident_str() == "loc"
}

/// `~name` after an op: the capture table its location is tagged with.
fn capture_tag(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.bump(Tilde);
    let n = p.start();
    if p.at(Identifier) || p.at(StringLiteral) {
        p.bump_any();
    } else {
        p.err_expected("the name of a capture table");
    }
    n.complete(p, NodeKind::Name);
    m.complete(p, NodeKind::CaptureTag)
}

/// `loc(...)` after an op or a block argument.
fn parse_trailing_loc(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.bump(Identifier);
    loc_rest(p);
    m.complete(p, NodeKind::Loc)
}

/// `( location )` after the `loc` keyword (already consumed).
pub(super) fn loc_rest(p: &mut Parser) {
    if p.expect(LParen) {
        p.scope(TokenSet::EMPTY.with(RParen), |p| {
            p.syntax_scope(loc_syntax, |p| {
                loc_value(p);
            });
        });
        p.expect(RParen);
    }
}

/// `unknown`, `"file":1:2`, `"name"`, `"name"(loc)`, `callsite(a at b)`, `fused[a, b]`, `source(0, 3, 5)`,
/// `#alias`.
pub(super) fn loc_value(p: &mut Parser) -> CompletedMarker {
    p.nested(|p| match p.peek() {
        Hash => {
            let m = p.start();
            p.attr_value();
            m.complete(p, NodeKind::LocRef)
        }
        Identifier => {
            let m = p.start();
            let word = p.cur_text().into_owned();
            p.bump_any();
            match word.as_str() {
                "unknown" => m.complete(p, NodeKind::LocUnknown),
                "callsite" => {
                    if p.expect(LParen) {
                        p.scope(TokenSet::EMPTY.with(RParen), |p| {
                            loc_value(p);
                            p.expect_kw("at");
                            loc_value(p);
                        });
                        p.expect(RParen);
                    }
                    m.complete(p, NodeKind::LocCallsite)
                }
                // `source(file, first, last)`: tokens of a front end's buffer
                "source" => {
                    if p.expect(LParen) {
                        p.scope(TokenSet::EMPTY.with(RParen), |p| {
                            p.expect(IntLiteral);
                            p.expect(Comma);
                            p.expect(IntLiteral);
                            p.expect(Comma);
                            p.expect(IntLiteral);
                        });
                        p.expect(RParen);
                    }
                    m.complete(p, NodeKind::LocSource)
                }
                "fused" => {
                    if p.eat(LAngle) {
                        p.attr_value();
                        p.expect(RAngle);
                    }
                    if p.expect(LBracket) {
                        p.delimited(RBracket, Some(Comma), |p| {
                            loc_value(p);
                        });
                    }
                    m.complete(p, NodeKind::LocFused)
                }
                _ => {
                    p.err_expected("a location");
                    m.complete(p, NodeKind::Error)
                }
            }
        }
        StringLiteral => {
            let m = p.start();
            p.bump_any();
            if p.eat(Colon) {
                p.expect(IntLiteral);
                if p.expect(Colon) {
                    p.expect(IntLiteral);
                }
                // `"f":3:5 to 3:9`: the stretch of the file, the end exclusive
                if p.at(Identifier) && p.cur_text() == "to" {
                    p.bump(Identifier);
                    p.expect(IntLiteral);
                    if p.expect(Colon) {
                        p.expect(IntLiteral);
                    }
                }
                m.complete(p, NodeKind::LocFile)
            } else {
                if p.eat(LParen) {
                    p.scope(TokenSet::EMPTY.with(RParen), |p| {
                        loc_value(p);
                    });
                    p.expect(RParen);
                }
                m.complete(p, NodeKind::LocName)
            }
        }
        _ => p.err_node("a location"),
    })
}

// MARK: Helpers for custom op parsers
//
// What a dialect's `parse_op` is built from. Each parses one syntactic piece, always returns
// a node, and reports problems through the parser instead of returning a flag.
impl Parser<'_, '_, '_> {
    /// `%a`, `%0`, `%r#1`.
    pub fn value_use(&mut self) -> CompletedMarker {
        value_use(self)
    }

    /// `%a`: the definition of a value (a loop variable, a block argument). Result lists are
    /// the core's: they allow `%r:2` and end in `=`.
    pub fn value_def(&mut self) -> CompletedMarker {
        value_def(self, false)
    }

    /// `%a, %b, %c`: zero or more value uses separated by commas. Stops before the first
    /// token that is not a comma after a use, so it composes with whatever follows.
    pub fn operands(&mut self) -> CompletedMarker {
        operands(self)
    }

    /// `( … )` or `[ … ]` around comma separated value uses.
    pub fn operands_in(&mut self, open: IrTokenKind, close: IrTokenKind) -> CompletedMarker {
        operand_list_in(self, open, close)
    }

    /// `i32, f32`: one or more comma separated types.
    pub fn types(&mut self) -> CompletedMarker {
        types(self)
    }

    /// `: type`
    pub fn colon_type(&mut self) -> CompletedMarker {
        let m = self.start();
        if self.expect(Colon) {
            parse_type(self);
        }
        m.complete(self, NodeKind::TypeSign)
    }

    /// `: type, type, ...`
    pub fn colon_types(&mut self) -> CompletedMarker {
        let m = self.start();
        if self.expect(Colon) {
            types(self);
        }
        m.complete(self, NodeKind::TypeSign)
    }

    /// `-> type` or `-> (type, ...)`, if an arrow follows.
    pub fn opt_result_types(&mut self) -> bool {
        if !self.eat(Arrow) {
            return false;
        }
        if self.at(LParen) {
            let m = self.start();
            self.bump(LParen);
            self.delimited(RParen, Some(Comma), |p| {
                parse_type(p);
            });
            m.complete(self, NodeKind::ExprList);
        } else {
            parse_type(self);
        }
        true
    }

    /// `^bb1` or `^bb1(%x, %y : i32, i64)`.
    pub fn successor(&mut self) -> CompletedMarker {
        successor(self)
    }

    /// `{ block* }`.
    pub fn region(&mut self) -> CompletedMarker {
        parse_region(self)
    }

    /// `{ key = value, flag }`; reports an error if no `{` follows.
    pub fn attr_dict(&mut self) -> CompletedMarker {
        if !(self.at(LBrace) || (self.at(Hash) && self.nth_at(1, LBrace))) {
            return self.err_node("an attribute dictionary (`{ ... }`)");
        }
        parse_attr_dict(self)
    }

    /// An attribute dictionary, if one follows: `#{ … }` always, and `{ … }` when its
    /// contents say it is not a region (see [`BraceKind`]). Safe before an op's region, which
    /// MLIR cannot do without an `attributes` keyword.
    pub fn opt_attr_dict(&mut self) -> bool {
        if self.at(Hash) && self.nth_at(1, LBrace) {
            parse_attr_dict(self);
            return true;
        }
        if self.at(LBrace) && brace_kind(self) == BraceKind::Attrs {
            parse_attr_dict(self);
            return true;
        }
        false
    }

    /// What the `{` at the cursor opens: an attribute dictionary or a region.
    pub fn brace_kind(&self) -> BraceKind {
        brace_kind(self)
    }

    /// `attributes { … }`, if the keyword follows.
    pub fn opt_attributes(&mut self) -> bool {
        // `#{...}` is the short spelling of `attributes {...}`
        if self.at(Hash) && self.nth_at(1, LBrace) {
            self.bump_any();
            self.attr_dict();
            return true;
        }
        if !self.opt_keyword("attributes") {
            return false;
        }
        self.attr_dict();
        true
    }

    /// Consume the identifier `kw` if it is next.
    pub fn opt_keyword(&mut self, kw: &str) -> bool {
        if self.at(Identifier) && self.cur_text() == kw {
            self.bump_any();
            true
        } else {
            false
        }
    }

    /// `(%a: i32, %b: f32 {attrs})`: a parameter list, as a `ParamList`.
    pub fn param_list(&mut self) -> CompletedMarker {
        let m = self.start();
        if self.expect(LParen) {
            self.delimited(RParen, Some(Comma), |p| {
                let item = p.start();
                value_def(p, false);
                if p.expect(Colon) {
                    parse_type(p);
                }
                if p.at(LBrace) {
                    parse_attr_dict(p);
                }
                if at_loc(p) {
                    parse_trailing_loc(p);
                }
                item.complete(p, NodeKind::ParamItem);
            });
        }
        m.complete(self, NodeKind::ParamList)
    }

    /// `@name`, `@outer::@inner`.
    pub fn symbol_ref(&mut self) -> CompletedMarker {
        if !self.at(At) {
            return self.err_node("a symbol reference (`@name`)");
        }
        let m = self.start();
        parse_symbol_ref(self, m)
    }

    /// `public`, `private` or `nested`, if one follows.
    pub fn visibility(&mut self) -> bool {
        if self.at(Identifier)
            && matches!(self.cur_text().as_ref(), "public" | "private" | "nested")
        {
            let m = self.start();
            self.bump_any();
            m.complete(self, NodeKind::Visibility);
            true
        } else {
            false
        }
    }

    /// The `(…)` of a `loc` whose keyword the caller already consumed.
    pub fn loc_rest(&mut self) {
        loc_rest(self)
    }
}

// MARK: Syntax help

type Row = fn(SyntaxScope) -> SyntaxScope;

fn row(b: AnnotatedStringBuilder, label: &str, example: Row) -> AnnotatedStringBuilder {
    b.plain("\n  ")
        .emphasis(format!("{label:<10}"))
        .syntax(example)
}

fn op_syntax() -> AnnotatedString {
    let b = AnnotatedString::builder().plain("an operation is written two ways:");
    let b = row(b, "custom", |s| {
        s.value("%r")
            .operator(" = ")
            .op("dialect.op")
            .plain(" ... ")
            .punct(": ")
            .ty("i32")
    });
    let b = row(b, "generic", |s| {
        s.value("%r")
            .operator(" = ")
            .string("\"dialect.op\"")
            .punct("(")
            .value("%a")
            .punct(", ")
            .value("%b")
            .punct(") : (")
            .ty("i32")
            .punct(", ")
            .ty("i32")
            .punct(") -> ")
            .ty("i32")
    });
    b.build()
}

fn generic_op_syntax() -> AnnotatedString {
    let b = AnnotatedString::builder()
        .plain("generic form, parts in this order (all but the type are optional):");
    let b = row(b, "operands", |s| {
        s.punct("(").value("%a").punct(", ").value("%b").punct(")")
    });
    let b = row(b, "successors", |s| {
        s.punct("[")
            .block("^bb1")
            .punct(", ")
            .block("^bb2")
            .punct("]")
    });
    let b = row(b, "properties", |s| {
        s.punct("<{ ").plain("key = value").punct(" }>")
    });
    let b = row(b, "regions", |s| s.punct("({ ... }, { ... })"));
    let b = row(b, "attributes", |s| {
        s.punct("{ ").plain("key = value").punct(" }")
    });
    let b = row(b, "type", |s| {
        s.punct(": (")
            .ty("i32")
            .punct(", ")
            .ty("f32")
            .punct(") -> ")
            .ty("i32")
    });
    b.build()
}

fn region_syntax() -> AnnotatedString {
    let b = AnnotatedString::builder().plain("a region is blocks in braces:");
    let b = row(b, "block", |s| {
        s.block("^bb0")
            .punct("(")
            .value("%a")
            .punct(": ")
            .ty("i32")
            .punct("):")
            .plain("  ops...")
    });
    let b = row(b, "entry", |s| {
        s.punct("{ ")
            .plain("ops...")
            .punct(" }")
            .comment("   first label is optional")
    });
    b.build()
}

fn loc_syntax() -> AnnotatedString {
    let b = AnnotatedString::builder().plain("a location is one of:");
    let b = row(b, "file", |s| {
        s.keyword("loc")
            .punct("(")
            .string("\"f.dil\"")
            .punct(":")
            .number("3")
            .punct(":")
            .number("5")
            .punct(")")
    });
    let b = row(b, "name", |s| {
        s.keyword("loc").punct("(").string("\"name\"").punct(")")
    });
    let b = row(b, "unknown", |s| {
        s.keyword("loc").punct("(").keyword("unknown").punct(")")
    });
    let b = row(b, "callsite", |s| {
        s.keyword("callsite")
            .punct("(")
            .plain("a ")
            .keyword("at")
            .plain(" b")
            .punct(")")
    });
    let b = row(b, "fused", |s| {
        s.keyword("fused").punct("[").plain("a, b").punct("]")
    });
    b.build()
}
