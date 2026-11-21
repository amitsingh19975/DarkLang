//! Grammar, as close to MLIR's as practical. Dialects parse their own bodies through
//! `IrCstParser`; everything else is here.
//!
//! ```text
//! #alias = attribute            !alias = type
//!
//! attribute  1   2.5 : f32   "s"   true   {k = v, flag}   [a, b]   @sym   @a::@b
//!            i32   !dialect.type<…>   #alias   #dialect.attr<…>   dense<…> : tensor<…>
//! type       i32  i7  i4096  f32  index  tensor<4x?xf32>  (i32) -> i32
//!            !dialect.type<…>   !alias
//! ```
//!
//! Plain procedural code: every function parses what it can, always completes its node and
//! returns it. Failures are reported through the parser and show up as `Error` nodes, so
//! callers never branch on success. Recovery sets are pushed with `Parser::scope`; loops use
//! `Parser::delimited` / `Parser::repeat`; recursive rules go through `Parser::nested`.
//!
//! Which names are builtin is not decided here. A bare identifier in type position is a
//! `BuiltinType` named by that identifier (`i32`, `i7`, `i4096`, `f16`, `index`, ...; integer
//! widths are arbitrary), and the builtin dialect claims the parametric ones (`tensor<…>`).
//! Whether the name is valid is the converter's job.

use dark_lang_diagnostics::annotated_string::{
    AnnotatedString, AnnotatedStringBuilder, SyntaxScope,
};

use crate::{
    lexer::tokens::IrTokenKind::{self, *},
    parser::{
        cst::{
            dialect::CstParserResult,
            marker::{CompletedMarker, Marker},
            node::NodeKind,
            op,
            parser::{Parser, TokenSet},
        },
        ir::dialect::dialect::ParseContext,
    },
};

/// Tokens that begin a top-level item.
const ITEM_START: TokenSet = TokenSet::new(&[Hash, Bang, Tilde]);

pub fn parse(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.eat(FileStart);
    // ops may start at file level too, so recovery resumes at the next statement
    p.with_statement_start(at_item_start, |p| {
        while !p.at_eof() {
            if !p.try_splice() {
                item(p); // always consumes at least one token
            }
        }
    });
    p.bump(FileEnd);
    m.complete(p, NodeKind::Module)
}

/// A chunk of the file's top-level items, parsed on its own (see `parallel`). Its node is the
/// one `Splice` replaces: its children become children of the node open where it is spliced in.
pub(super) fn parse_items_chunk(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.with_statement_start(at_item_start, |p| {
        while !p.at_eof() {
            item(p);
        }
    });
    m.complete(p, NodeKind::Module)
}

/// Where recovery at file level resumes: an alias, or anything that starts a statement.
fn at_item_start(p: &Parser) -> bool {
    ITEM_START.contains(p.peek()) || op::at_statement_start(p)
}

fn item(p: &mut Parser) {
    p.syntax_scope(item_syntax, item_inner);
}

fn item_inner(p: &mut Parser) {
    match p.peek() {
        Hash => {
            parse_alias(p, AliasKind::Attr);
        }
        Bang => {
            parse_alias(p, AliasKind::Type);
        }
        Tilde => {
            parse_capture_table(p);
        }
        _ => op::statement(p),
    }
}

/// `~name = [ part = loc(…), … ]`, with an optional `;`: the named spans of one source expression. The name is not declared here: the converter finds
/// them all, reports a repeated one and a part named twice, and resolves a use that comes before the definition.
fn parse_capture_table(p: &mut Parser) -> CompletedMarker {
    p.syntax_scope(capture_table_syntax, |p| {
        let m = p.start();
        p.bump(Tilde);
        p.scope(ITEM_START.with(Semi), |p| {
            let n = p.start();
            parse_value_name(p);
            n.complete(p, NodeKind::Name);
            p.expect(Eq);
            if p.expect(LBracket) {
                p.delimited(RBracket, Some(Comma), |p| {
                    let entry = p.start();
                    let n = p.start();
                    parse_value_name(p);
                    n.complete(p, NodeKind::Name);
                    if p.expect(Eq) {
                        let l = p.start();
                        if p.at(Identifier) && p.cur_text() == "loc" {
                            p.bump(Identifier);
                            op::loc_rest(p);
                        } else {
                            p.err_expected("`loc(…)`");
                        }
                        l.complete(p, NodeKind::Loc);
                    }
                    entry.complete(p, NodeKind::CaptureEntry);
                });
            }
        });
        p.eat(Semi);
        m.complete(p, NodeKind::CaptureTable)
    })
}

fn capture_table_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.attr("~name")
                .operator(" = ")
                .punct("[")
                .plain("part")
                .operator(" = ")
                .keyword("loc")
                .punct("(")
                .string("\"f.dk\"")
                .punct(":")
                .number("3")
                .punct(":")
                .number("5")
                .plain(" to ")
                .number("3")
                .punct(":")
                .number("9")
                .punct(")")
                .punct(", ...]")
        })
        .build()
}

fn is_literal(t: IrTokenKind) -> bool {
    matches!(
        t,
        StringLiteral
            | IntLiteral
            | CharLiteral
            | FloatLiteral
            | TrueBoolLiteral
            | FalseBoolLiteral
    )
}

/// 1. "name with space"
/// 2. X.Y.Z where X,y, and Z can be number or word
/// 3. 2.312
///
/// `None` (after reporting) when no name starts here.
fn parse_value_name<'buf>(p: &mut Parser<'buf, '_, '_>) -> Option<std::borrow::Cow<'buf, str>> {
    use std::borrow::Cow;
    if p.at(StringLiteral) {
        let start = p.buf.get_token_offset(p.pos()) as usize;
        let len = p.cur_text().len();
        p.bump_any();
        return Some(Cow::Borrowed(&p.buf.source.as_str()[start..start + len]));
    }

    let t = p.peek();
    if t != Identifier && !is_literal(t) {
        p.err_bump("a valid value id or alias name");
        return None;
    }

    let first_tok = p.pos();
    let start = p.buf.get_token_offset(first_tok) as usize;
    let first_len = if t == Identifier {
        p.buf.value_store.identifiers().get(p.buf.get_identifier(first_tok)).len()
    } else {
        p.cur_text().len()
    };
    let mut end = start + first_len;
    let mut contiguous = true;
    p.bump_any();

    if !p.at(Dot)
        || !matches!(
            p.nth(1),
            Identifier | TrueBoolLiteral | IntLiteral | FalseBoolLiteral | FloatLiteral
        )
    {
        if t == Identifier {
            let id = p.buf.get_identifier(first_tok);
            return Some(Cow::Borrowed(p.buf.value_store.identifiers().get(id)));
        }
        return Some(Cow::Borrowed(&p.buf.source.as_str()[start..end]));
    }

    let mut fallback: Option<String> = None;
    while p.at(Dot)
        && matches!(
            p.nth(1),
            Identifier | TrueBoolLiteral | IntLiteral | FalseBoolLiteral | FloatLiteral
        )
    {
        let dot_glued = p.glued();
        p.bump_any(); // `.`
        let seg_glued = p.glued();
        let seg_tok = p.pos();
        let seg_off = p.buf.get_token_offset(seg_tok) as usize;
        let seg_len = if p.peek() == Identifier {
            p.buf.value_store.identifiers().get(p.buf.get_identifier(seg_tok)).len()
        } else {
            p.cur_text().len()
        };
        if contiguous && dot_glued && seg_glued {
            end = seg_off + seg_len;
        } else {
            let s = fallback.get_or_insert_with(|| p.buf.source.as_str()[start..end].to_owned());
            contiguous = false;
            s.push('.');
            s.push_str(&p.cur_text());
        }
        p.bump_any();
    }
    Some(match fallback {
        Some(s) => Cow::Owned(s),
        None => Cow::Borrowed(&p.buf.source.as_str()[start..end]),
    })
}

pub(super) fn parse_op_name<'buf>(
    p: &mut Parser<'buf, '_, '_>,
) -> Option<std::borrow::Cow<'buf, str>> {
    use std::borrow::Cow;
    if !p.at(Identifier) {
        p.err_bump("identifier");
        return None;
    }

    let first_tok = p.pos();
    let first_id = p.buf.get_identifier(first_tok);
    let first_str = p.buf.value_store.identifiers().get(first_id);
    let start = p.buf.get_token_offset(first_tok) as usize;
    let mut end = start + first_str.len();
    p.bump_any();

    if !p.at(Dot) || !matches!(p.nth(1), Identifier | IntLiteral) {
        return Some(Cow::Borrowed(first_str));
    }

    let mut contiguous = true;
    let mut fallback: Option<String> = None;
    while p.at(Dot) && matches!(p.nth(1), Identifier | IntLiteral) {
        let dot_glued = p.glued();
        p.bump_any(); // `.`
        let seg_glued = p.glued();
        let seg_tok = p.pos();
        let seg_off = p.buf.get_token_offset(seg_tok) as usize;
        let seg_len = if p.peek() == Identifier {
            p.buf.value_store.identifiers().get(p.buf.get_identifier(seg_tok)).len()
        } else {
            p.cur_text().len()
        };
        if contiguous && dot_glued && seg_glued {
            end = seg_off + seg_len;
        } else {
            let s = fallback.get_or_insert_with(|| p.buf.source.as_str()[start..end].to_owned());
            contiguous = false;
            s.push('.');
            s.push_str(&p.cur_text());
        }
        p.bump_any();
    }
    Some(match fallback {
        Some(s) => Cow::Owned(s),
        None => Cow::Borrowed(&p.buf.source.as_str()[start..end]),
    })
}

/// Offer `name` (already consumed) to its dialect's CST parser. `true` if the dialect
/// parsed the rest.
fn dialect_parse(p: &mut Parser, name: &str, ctx: ParseContext) -> bool {
    if let (Some(dialect), _) = p.resolve_dialect(name, ctx)
        && let Some(d) = dialect.as_cst_parser()
    {
        return d.parse(p, name, ctx) == CstParserResult::Success;
    }
    false
}

// MARK: Aliases

#[derive(Clone, Copy, PartialEq, Eq)]
enum AliasKind {
    /// `#name = attribute`
    Attr,
    /// `!name = type`
    Type,
}

/// `#name = attribute` or `!name = type`, with an optional `;`.
///
/// The name is declared before the value is parsed, so a value may refer to its own alias
/// (recursive types rely on this).
fn parse_alias(p: &mut Parser, kind: AliasKind) -> CompletedMarker {
    let help: fn() -> AnnotatedString = match kind {
        AliasKind::Attr => attr_alias_syntax,
        AliasKind::Type => type_alias_syntax,
    };
    p.syntax_scope(help, |p| alias_inner(p, kind))
}

fn alias_inner(p: &mut Parser, kind: AliasKind) -> CompletedMarker {
    let (sigil, node) = match kind {
        AliasKind::Attr => (Hash, NodeKind::AttrAlias),
        AliasKind::Type => (Bang, NodeKind::TypeAlias),
    };

    let m = p.start();
    p.bump(sigil);

    p.scope(ITEM_START.with(Semi), |p| {
        let name_at = p.pos();
        let n = p.start();
        let name = parse_value_name(p);
        n.complete(p, NodeKind::Name);

        if let Some(name) = name {
            let name: &str = &name;
            let (first, label) = match kind {
                AliasKind::Attr => (p.declare_attr_alias(name, name_at), "attribute"),
                AliasKind::Type => (p.declare_type_alias(name, name_at), "type"),
            };
            if let Some(first) = first {
                p.err_duplicate_alias(label, name, name_at, first);
            }
        }

        p.expect(Eq); // missing `=`: report, still parse the value

        let v = p.start();
        match kind {
            AliasKind::Attr => {
                parse_attr_value(p, ParseContext::AttrAlias);
            }
            AliasKind::Type => {
                parse_type(p);
            }
        }
        v.complete(p, NodeKind::AliasValue);
    });

    p.eat(Semi);
    m.complete(p, node)
}

// MARK: Attribute values

fn parse_attr_value(p: &mut Parser, ctx: ParseContext) -> CompletedMarker {
    attr_value_with(p, ctx, true)
}

/// `typed`: whether a literal may carry a `: type` suffix (`1 : i32`). Custom op syntax that
/// owns the `:` itself passes `false`.
fn attr_value_with(p: &mut Parser, ctx: ParseContext, typed: bool) -> CompletedMarker {
    p.nested(|p| p.syntax_scope(attr_value_syntax, |p| attr_value_inner(p, ctx, typed)))
}

fn attr_value_inner(p: &mut Parser, ctx: ParseContext, typed: bool) -> CompletedMarker {
    let m = p.start();

    match p.peek() {
        t if is_literal(t) => {
            let l = p.start();
            p.bump_any();
            l.complete(p, NodeKind::Literal);
            if typed {
                typed_suffix(p);
            }
        }
        // `-3`, `+2.5`: the sign is part of the literal node
        Minus | Plus if matches!(p.nth(1), IntLiteral | FloatLiteral) => {
            let l = p.start();
            p.bump_any();
            p.bump_any();
            l.complete(p, NodeKind::Literal);
            if typed {
                typed_suffix(p);
            }
        }
        LBrace => {
            parse_attr_dict(p);
        }
        LBracket => {
            parse_attr_list(p);
        }
        // a type is an attribute too
        Bang | LParen => {
            parse_type(p);
        }
        At => return parse_symbol_ref(p, m),
        Hash => return parse_hash_attr(p, m, ctx),
        Identifier => return parse_bare_attr(p, m, ctx),
        _ => {
            p.err_node("an attribute value");
        }
    }

    m.complete(p, NodeKind::AttrValue)
}

/// `: type` after a literal.
fn typed_suffix(p: &mut Parser) {
    if p.eat(Colon) {
        parse_type(p);
    }
}

/// `@name`, `@"quoted name"`, `@outer::@inner::@leaf`
pub(super) fn parse_symbol_ref(p: &mut Parser, m: Marker) -> CompletedMarker {
    p.syntax_scope(symbol_ref_syntax, |p| symbol_ref_inner(p, m))
}

fn symbol_ref_inner(p: &mut Parser, m: Marker) -> CompletedMarker {
    p.bump(At);
    symbol_segment(p);
    while p.at(ColonColon) && p.nth_at(1, At) {
        p.bump(ColonColon);
        p.bump(At);
        symbol_segment(p);
    }
    m.complete(p, NodeKind::SymboldRef)
}

fn symbol_segment(p: &mut Parser) {
    let n = p.start();
    if matches!(p.peek(), Identifier | StringLiteral) {
        p.bump_any();
    } else {
        p.err_bump("a symbol name");
    }
    n.complete(p, NodeKind::Name);
}

/// `#alias` or `#dialect.name<…>` (a declared alias first, as in MLIR; else the dialect; else
/// the generic `<…>` body).
fn parse_hash_attr(p: &mut Parser, m: Marker, ctx: ParseContext) -> CompletedMarker {
    p.bump(Hash);

    let n = p.start();
    let name = parse_value_name(p);
    n.complete(p, NodeKind::Name);
    let Some(name) = name else {
        return m.complete(p, NodeKind::AttrValue);
    };
    let name: &str = &name;

    // like MLIR, a declared alias wins over a dialect attribute of the same name
    if !p.at(LAngle) && p.is_attr_alias(name) {
        return m.complete(p, NodeKind::AttrRef);
    }

    if dialect_parse(p, name, ctx) {
        return m.complete(p, NodeKind::AttrValue);
    }

    if p.at(LAngle) {
        parse_dialect_attr(p);
    }
    // otherwise a reference to an alias defined later (or never): the converter reports it
    m.complete(p, NodeKind::AttrValue)
}

/// A bare identifier in attribute position: a builtin attribute the builtin dialect claims
/// (`dense<…> : T`, `unit`, ...), or else a builtin type (`i32`, `tensor<…>`).
fn parse_bare_attr(p: &mut Parser, m: Marker, ctx: ParseContext) -> CompletedMarker {
    let ty = p.start();
    let name = bump_name(p);

    if dialect_parse(p, name, ctx) {
        // the dialect took the identifier as an attribute: no type node around it
        ty.abandon(p);
        return m.complete(p, NodeKind::AttrValue);
    }

    builtin_type_rest(p, ty, name);
    m.complete(p, NodeKind::AttrValue)
}

/// Consume the current identifier as a `Name` node and return its text.
fn bump_name<'buf>(p: &mut Parser<'buf, '_, '_>) -> &'buf str {
    let id = p.buf.get_identifier(p.pos());
    let name = p.buf.value_store.identifiers().get(id);
    let n = p.start();
    p.bump(Identifier);
    n.complete(p, NodeKind::Name);
    name
}

/// `{ key = value, key, ... }`
pub(super) fn parse_attr_dict(p: &mut Parser) -> CompletedMarker {
    p.syntax_scope(attr_dict_syntax, attr_dict_inner)
}

fn attr_dict_inner(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    // `#{ … }`: the introducer makes it unambiguous next to a region
    p.eat(Hash);
    p.bump(LBrace);

    p.delimited(RBrace, Some(Comma), |p| {
        let entry = p.start();

        let k = p.start();
        parse_value_name(p);
        k.complete(p, NodeKind::AttrKey);

        if p.eat(Eq) {
            parse_attr_value(p, ParseContext::AttrValue);
        }
        entry.complete(p, NodeKind::AttrEntry);
    });

    m.complete(p, NodeKind::AttrDict)
}

/// `[ value, ... ]`
fn parse_attr_list(p: &mut Parser) -> CompletedMarker {
    p.syntax_scope(attr_list_syntax, attr_list_inner)
}

fn attr_list_inner(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.bump(LBracket);
    p.delimited(RBracket, Some(Comma), |p| {
        parse_attr_value(p, ParseContext::AttrValue);
    });
    m.complete(p, NodeKind::AttrList)
}

/// `< value, ... >`: the generic body of a dialect attribute or type nobody parses specially.
fn parse_dialect_attr(p: &mut Parser) -> CompletedMarker {
    p.syntax_scope(dialect_attr_syntax, dialect_attr_inner)
}

fn dialect_attr_inner(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.bump(LAngle);
    p.delimited(RAngle, Some(Comma), |p| {
        // `key = value`: an entry of a map (`#dlti.map<"a" = 1 : i32>`, `#dlti.dl_spec<i64 = 64 : i32>`)
        let entry = p.start();
        // a shape run: `16x64xi8`, `?x4xf32`, `[4]xf32` (an element type is the last of the run)
        if matches!(p.peek(), IntLiteral | Question | Star | LBracket) && p.nth_at(1, Identifier) {
            let run = p.start();
            p.bump_any();
            while p.glued()
                && matches!(p.peek(), Identifier | IntLiteral | Question | Star | LBracket | RBracket)
            {
                p.bump_any();
            }
            if p.at(Bang) && p.glued() {
                p.ty();
            }
            if p.at(LAngle) && p.glued() {
                parse_dialect_attr(p);
            }
            run.complete(p, NodeKind::ShapeDims);
            entry.abandon(p);
            return;
        }
        // `0.5:128`: a number, a colon and a number are two values, not a literal with a type
        let pair = matches!(p.peek(), IntLiteral | FloatLiteral) && p.nth_at(1, Colon) && (p.nth_at(2, IntLiteral) || p.nth_at(2, FloatLiteral));
        if pair {
            attr_value_with(p, ParseContext::AttrValue, false);
        } else {
            parse_attr_value(p, ParseContext::AttrValue);
        }
        if p.eat(Eq) {
            parse_attr_value(p, ParseContext::AttrValue);
            entry.complete(p, NodeKind::Field);
        } else if p.at(Identifier) {
            // `partial sum`: words one after another (`#shard<partial sum>`), one entry
            while p.at(Identifier) {
                parse_attr_value(p, ParseContext::AttrValue);
            }
            entry.complete(p, NodeKind::ParamItem);
        } else if p.at(Colon) {
            // `i8:f32`, `0.5:128`: values joined by colons (`!quant.uniform<i8:f32, 0.5:128>`), one entry
            while p.eat(Colon) {
                parse_attr_value(p, ParseContext::AttrValue);
            }
            entry.complete(p, NodeKind::ParamItem);
        } else {
            entry.abandon(p);
        }
    });
    m.complete(p, NodeKind::AttrDialect)
}

// MARK: Types

/// `i32`, `index`, `tensor<…>`, `(i32) -> i32`, `!dialect.name<…>`, `!alias`
pub(super) fn parse_type(p: &mut Parser) -> CompletedMarker {
    p.nested(|p| p.syntax_scope(type_syntax, type_inner))
}

fn type_inner(p: &mut Parser) -> CompletedMarker {
    match p.peek() {
        Bang => dialect_type(p),
        At => symbol_type(p),
        LParen => function_type(p),
        Identifier => {
            let m = p.start();
            let name = bump_name(p);
            builtin_type_rest(p, m, name)
        }
        _ => p.err_node("a type"),
    }
}

/// `@matrix<i32, 4, 4>`: a `type.def` symbol applied to arguments (the arguments are optional).
fn symbol_type(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.symbol_ref();
    if p.at(LAngle) {
        p.generic_args();
    }
    m.complete(p, NodeKind::SymbolType)
}

/// `<T: integer, N: index>`, or `<T>` for a parameter with no constraint
fn generic_header_inner(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.expect(LAngle);
    p.delimited(RAngle, Some(Comma), |p| {
        let param = p.start();
        let n = p.start();
        if p.at(Identifier) {
            p.bump_any();
        } else {
            p.err_bump("a parameter name");
        }
        n.complete(p, NodeKind::Name);
        // no `: trait` makes a universal parameter: anything goes until it is instantiated
        if p.at(Colon) {
            p.bump(Colon);
            parse_type(p);
        }
        param.complete(p, NodeKind::GenericParam);
    });
    m.complete(p, NodeKind::GenericHeader)
}

/// `<i32, 16>`
fn generic_args_inner(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.expect(LAngle);
    p.delimited(RAngle, Some(Comma), |p| {
        // a symbol here is a `type.def` application (`@pair<i32>`), not a symbol attribute
        if p.at(At) {
            p.nested(symbol_type);
        } else {
            parse_attr_value(p, ParseContext::AttrValue);
        }
    });
    m.complete(p, NodeKind::GenericArgs)
}

/// `!alias`, or `!dialect.name<params>` (a declared alias first, as in MLIR; else the dialect
/// that owns the name; else the generic `<…>` body).
fn dialect_type(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.bump(Bang);

    let n = p.start();
    let name = parse_value_name(p);
    n.complete(p, NodeKind::Name);

    let Some(name) = name else {
        return m.complete(p, NodeKind::Type);
    };
    let name: &str = &name;

    // like MLIR, a declared alias wins over a dialect type of the same name
    if !p.at(LAngle) && p.is_type_alias(name) {
        return m.complete(p, NodeKind::TypeRef);
    }

    if dialect_parse(p, name, ParseContext::TypeInner) {
        return m.complete(p, NodeKind::Type);
    }

    if p.at(LAngle) {
        parse_dialect_attr(p);
    }

    m.complete(p, NodeKind::Type)
}

/// After the name of a builtin type: offer it to the dialect that owns it (`tensor<4xf32>`
/// is the builtin dialect's), else parse generic `<params>` if present.
fn builtin_type_rest(p: &mut Parser, m: Marker, name: &str) -> CompletedMarker {
    if !dialect_parse(p, name, ParseContext::TypeInner) && p.at(LAngle) {
        parse_dialect_attr(p);
    }
    m.complete(p, NodeKind::BuiltinType)
}

/// `(i32, f32) -> i32` or `(i32) -> (i32, f32)`
fn function_type(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    type_list(p);
    if p.expect(Arrow) {
        if p.at(LParen) {
            type_list(p);
        } else {
            parse_type(p);
        }
    }
    m.complete(p, NodeKind::FuncType)
}

/// `( type, ... )` as an `ExprList`.
fn type_list(p: &mut Parser) -> CompletedMarker {
    let l = p.start();
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| {
            parse_type(p);
        });
    }
    l.complete(p, NodeKind::ExprList)
}

// MARK: Public grammar API
//
// Entry points for dialect parsers (`IrCstParser`) that embed attribute values or types in
// their own syntax.
impl Parser<'_, '_, '_> {
    /// An attribute value in nested position, including a `: type` suffix on literals:
    /// literal, `{…}`, `[…]`, a type, `@symbol`, `#alias`, or `#dialect.name<…>`.
    pub fn attr_value(&mut self) -> CompletedMarker {
        parse_attr_value(self, ParseContext::AttrValue)
    }

    /// Like [`attr_value`](Self::attr_value) but never consumes a `: type` after a literal,
    /// for syntax that owns the `:` (`arith.constant 1 : i32`).
    pub fn attr_value_untyped(&mut self) -> CompletedMarker {
        attr_value_with(self, ParseContext::AttrValue, false)
    }

    /// The generic `< value, ... >` body of a dialect attribute or type: attribute values
    /// separated by commas. Requires the current token to be `<`.
    pub fn attr_params(&mut self) -> CompletedMarker {
        parse_dialect_attr(self)
    }

    /// A type: `i32`, `tensor<…>`, `(i32) -> i32`, `!dialect.name<…>`, `!alias`. Reports an
    /// error and returns an `Error` node if none starts here.
    pub fn ty(&mut self) -> CompletedMarker {
        parse_type(self)
    }

    /// The parameter header of a generic symbol: `<T: integer, N: index>`. Requires `<`.
    /// Dialects call it after the symbol name of a generic function or `type.def`.
    pub fn generic_header(&mut self) -> CompletedMarker {
        self.nested(|p| generic_header_inner(p))
    }

    /// The arguments binding a generic symbol: `<i32, 16>`. Requires `<`. Dialects call it
    /// after a `symbol_ref` (`func.call @f<i32>(...)`).
    pub fn generic_args(&mut self) -> CompletedMarker {
        self.nested(|p| generic_args_inner(p))
    }
}

// MARK: Syntax help
//
// Attached to every diagnostic reported while the matching rule is being parsed
// (`Parser::syntax_scope`); the innermost rule wins.

type Row = fn(SyntaxScope) -> SyntaxScope;

/// One labelled help row.
fn row(b: AnnotatedStringBuilder, label: &str, example: Row) -> AnnotatedStringBuilder {
    b.plain("\n  ")
        .emphasis(format!("{label:<10}"))
        .syntax(example)
}

fn item_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.attr("#name")
                .operator(" = ")
                .plain("attribute")
                .plain("   ")
                .ty("!name")
                .operator(" = ")
                .plain("type")
        })
        .build()
}

fn attr_alias_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| s.attr("#name").operator(" = ").plain("attribute"))
        .build()
}

fn type_alias_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| s.ty("!name").operator(" = ").plain("type"))
        .build()
}

fn attr_value_syntax() -> AnnotatedString {
    let b = AnnotatedString::builder().plain("an attribute value is one of:");
    let b = row(b, "literal", |s| {
        s.number("1")
            .punct(", ")
            .number("2.5")
            .operator(" : ")
            .ty("f32")
            .punct(", ")
            .string("\"text\"")
            .punct(", ")
            .boolean("true")
    });
    let b = row(b, "dict", |s| {
        s.punct("{ ")
            .plain("key")
            .operator(" = ")
            .plain("value")
            .punct(", ")
            .plain("flag")
            .punct(" }")
    });
    let b = row(b, "list", |s| s.punct("[ ").plain("value").punct(", ... ]"));
    let b = row(b, "type", |s| {
        s.ty("i32")
            .punct(", ")
            .ty("tensor<4xf32>")
            .punct(", ")
            .ty("!dialect.name")
    });
    let b = row(b, "symbol", |s| {
        s.global("@symbol").punct(", ").global("@a::@b")
    });
    let b = row(b, "alias", |s| s.attr("#alias"));
    let b = row(b, "dialect", |s| {
        s.attr("#dialect.name")
            .punct("<")
            .plain("value")
            .punct(", ...>")
    });
    b.build()
}

fn attr_dict_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.punct("{ ")
                .plain("key")
                .operator(" = ")
                .plain("value")
                .punct(", ")
                .plain("flag")
                .punct(" }")
        })
        .build()
}

fn attr_list_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| s.punct("[ ").plain("value").punct(", ... ]"))
        .build()
}

fn dialect_attr_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.plain("dialect.name")
                .punct("<")
                .plain("value")
                .punct(", ...>")
        })
        .build()
}

fn type_syntax() -> AnnotatedString {
    let b = AnnotatedString::builder().plain("a type is one of:");
    let b = row(b, "builtin", |s| {
        s.ty("i32")
            .punct(", ")
            .ty("i7")
            .punct(", ")
            .ty("f32")
            .punct(", ")
            .ty("index")
    });
    let b = row(b, "shaped", |s| {
        s.ty("tensor<4x?xf32>")
            .punct(", ")
            .ty("memref<8xi32>")
            .punct(", ")
            .ty("vector<4xf32>")
    });
    let b = row(b, "function", |s| {
        s.punct("(")
            .ty("i32")
            .punct(", ")
            .ty("f32")
            .punct(")")
            .operator(" -> ")
            .ty("i32")
    });
    let b = row(b, "dialect", |s| {
        s.ty("!dialect.name")
            .punct("<")
            .plain("param")
            .punct(", ...>")
    });
    let b = row(b, "alias", |s| s.ty("!alias"));
    b.build()
}

fn symbol_ref_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.global("@name")
                .plain("   or   ")
                .global("@outer::@inner")
                .plain("   or   ")
                .global("@\"quoted name\"")
        })
        .build()
}
