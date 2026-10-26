use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        dialect::ParseContext,
        dialect_reg::{ArcDialect, DialectId},
    },
};

use super::{
    dialect,
    kind::NodeKind,
    marker::CompletedMarker,
    parser::{Parser, TokenSet},
};

const ITEM_RECOVERY: TokenSet = TokenSet::new(&[
    IrTokenKind::Hash,
    IrTokenKind::Bang,
    IrTokenKind::Percentage,
    IrTokenKind::Semi,
]);

const ATTR_VALUE_RECOVERY: TokenSet = TokenSet::new(&[
    IrTokenKind::Comma,
    IrTokenKind::RBrace,
    IrTokenKind::RBracket,
    IrTokenKind::RParen,
    IrTokenKind::Semi,
]);

pub fn parse(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.eat(IrTokenKind::FileStart);
    while !p.at_eof() {
        item(p);
    }
    p.bump(IrTokenKind::FileEnd);
    m.complete(p, NodeKind::Moduel)
}

fn item(p: &mut Parser) {
    match p.peek() {
        IrTokenKind::Hash => attr_alias(p),
        IrTokenKind::Bang => attr_type(p),
        // `module @name { attrs }? { items }` — a (nestable) module block. Bespoke
        // structural syntax, NOT a dialect op; guard must precede the op arm.
        IrTokenKind::Identifier if p.cur_text() == "module" => module_item(p),
        IrTokenKind::Percentage | IrTokenKind::Identifier | IrTokenKind::StringLiteral => {
            dialect::op(p, crate::parser::dialect::ParseContext::ModuleItem);
        }
        _ => {
            p.err_recover("an item", ITEM_RECOVERY);
            // A semicolon synchronizes module items but does not begin one.
            p.eat(IrTokenKind::Semi);
        }
    }
}

/// `#name = value` or `#name = extend(#base) { ... }`.
fn attr_alias(p: &mut Parser) {
    let m = p.start();
    p.bump(IrTokenKind::Hash);
    op_name(p);
    p.expect(IrTokenKind::Eq);

    if p.at(IrTokenKind::Identifier) && p.cur_text() == "extend" {
        extend_attr(p);
    } else {
        attr_alias_value(p);
    }

    p.eat(IrTokenKind::Semi);
    m.complete(p, NodeKind::AttrAlias);
}

fn attr_alias_value(p: &mut Parser) {
    if !p.at(IrTokenKind::Identifier) {
        attr_value(p);
        return;
    }

    let m = p.start();
    let (name, _) = op_name(p);
    if let (Some(dialect), _) = resolve_dialect(p, name, ParseContext::AttrAlias) {
        if let Some(d) = dialect.as_cst_parser() {
            if !d.parse_op(p, name, ParseContext::AttrAlias) {
                p.err_expected("a valid attribute alias value");
            }
        }
    }
    m.complete(p, NodeKind::AttrValue);
}

fn alias_path(p: &mut Parser) {
    p.eat(IrTokenKind::ColonColon);
    name(p);
    while p.eat(IrTokenKind::ColonColon) {
        name(p);
    }
}

fn at_alias_path(p: &Parser) -> bool {
    if p.at(IrTokenKind::ColonColon) {
        return true;
    }
    if !matches!(
        p.peek(),
        IrTokenKind::Identifier | IrTokenKind::StringLiteral
    ) {
        return false;
    }

    let mut n = 1;
    while p.nth_at(n, IrTokenKind::Dot)
        && matches!(
            p.nth(n + 1),
            IrTokenKind::Identifier | IrTokenKind::IntLiteral
        )
    {
        n += 2;
    }
    p.nth_at(n, IrTokenKind::ColonColon)
}

fn extend_attr(p: &mut Parser) {
    let m = p.start();
    p.expect_kw("extend");
    p.expect(IrTokenKind::LParen);
    p.expect(IrTokenKind::Hash);
    name(p);
    p.expect(IrTokenKind::RParen);
    if p.at(IrTokenKind::LBrace) {
        attr_dict(p);
    } else {
        p.err_expected("an attribute dictionary");
    }
    m.complete(p, NodeKind::ExtendAttr);
}

/// `!name[(%T: type, ...)] = type-or-dialect-body`.
fn attr_type(p: &mut Parser) {
    let m = p.start();
    p.bump(IrTokenKind::Bang);
    p.expect(IrTokenKind::Identifier);

    if p.at(IrTokenKind::LParen) {
        alias_param_list(p);
    }
    p.expect(IrTokenKind::Eq);

    let candidate = peek_op_name(p);
    let dialect = resolve_dialect(p, &candidate, ParseContext::TypeAlias).0;
    if let Some(dialect) = dialect {
        if dialect.as_cst_parser().is_some() {
            let (name, _) = op_name(p);
            if let Some(d) = dialect.as_cst_parser() {
                if !d.parse_op(p, name, ParseContext::TypeAlias) {
                    p.err_expected("a valid type alias body");
                }
            }
        } else {
            type_expr(p);
        }
    } else {
        type_expr(p);
    }

    p.eat(IrTokenKind::Semi);
    m.complete(p, NodeKind::TypeAlias);
}

/// `(!T, !U, %N: const(i32))` — a parametric-alias parameter list.
///
/// A `!T` (type sigil) declares a type parameter; a `%N: <type>` declares a
/// const/value parameter whose type follows the colon.
fn alias_param_list(p: &mut Parser) {
    let m = p.start();
    p.bump(IrTokenKind::LParen);
    while !p.at(IrTokenKind::RParen) && !p.at_eof() {
        let item = p.start();
        if p.at(IrTokenKind::Percentage) {
            // Const/value parameter: `%N: <type>`.
            value_id(p);
            p.expect(IrTokenKind::Colon);
            type_expr(p);
        } else {
            // Type parameter: `!T` (the `!` is optional in type position).
            type_expr(p);
        }
        item.complete(p, NodeKind::ParamItem);
        if !p.eat(IrTokenKind::Comma) {
            break;
        }
    }
    p.expect(IrTokenKind::RParen);
    m.complete(p, NodeKind::ParamList);
}

fn peek_op_name(p: &Parser) -> String {
    if p.at(IrTokenKind::StringLiteral) {
        return p.cur_text().into_owned();
    }
    if !p.at(IrTokenKind::Identifier) {
        return String::new();
    }

    let mut name = p.cur_text().into_owned();
    let mut n = 1;
    while p.nth_at(n, IrTokenKind::Dot)
        && matches!(
            p.nth(n + 1),
            IrTokenKind::Identifier | IrTokenKind::IntLiteral
        )
    {
        name.push('.');
        name.push_str(&p.tok_text(TokenIndex::new(p.pos.value() + n as i32 + 1)));
        n += 2;
    }
    name
}

fn module_item(p: &mut Parser) {
    let m = p.start();
    p.bump_any();

    if p.at(IrTokenKind::At) {
        global_ref(p);
    }

    if at_attr_dict(p) {
        attr_dict(p);
    }

    p.expect(IrTokenKind::LBrace);

    while !p.at(IrTokenKind::RBrace) && !p.at_eof() {
        item(p);
    }

    p.expect(IrTokenKind::RBrace);
    p.eat(IrTokenKind::Semi);
    m.complete(p, NodeKind::Moduel);
}

pub fn value_id(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.expect(IrTokenKind::Percentage);
    if is_name_component(p.peek()) {
        p.bump_any();
    } else {
        p.err_expected("a value name");
    }

    while p.at(IrTokenKind::Dot) && is_name_component(p.nth(1)) {
        // skip '.'
        p.bump_any();
        // component
        p.bump_any();
    }
    m.complete(p, NodeKind::ValueId)
}

pub fn global_ref(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.expect(IrTokenKind::At);
    // @a::"b"::c
    name_path(p);
    m.complete(p, NodeKind::GlobalRef)
}

pub fn block_label(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.expect(IrTokenKind::Caret);
    p.expect(IrTokenKind::Identifier);
    m.complete(p, NodeKind::BlockLabel)
}

/// A (possibly dotted) name: `(ident | "string" | int) ( . (ident | "string" |
/// int) )*` — attr keys, field names, meta keys, affine vars. Unlike
/// `dotted_name` (op/type names, no mid-path string), a component may be a string
/// anywhere: `a."b".c`, `meta.flag.1`, `"quoted"`, `foo`.
pub fn name(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    if is_name_component(p.peek()) {
        p.bump_any();
    } else {
        p.err_expected("a name");
    }
    while p.at(IrTokenKind::Dot) && is_name_component(p.nth(1)) {
        p.bump_any(); // .
        p.bump_any(); // component
    }
    m.complete(p, NodeKind::Name)
}

/// A component of a dotted name or value id: an identifier or ANY literal
/// (numbers and bool keywords lex as their own tokens, strings cover `"quoted"`).
fn is_name_component(k: IrTokenKind) -> bool {
    matches!(
        k,
        IrTokenKind::Identifier
            | IrTokenKind::StringLiteral
            | IrTokenKind::IntLiteral
            | IrTokenKind::FloatLiteral
            | IrTokenKind::TrueBoolLiteral
            | IrTokenKind::FalseBoolLiteral
    )
}

pub fn literal(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    if matches!(p.peek(), IrTokenKind::Minus | IrTokenKind::Plus)
        && matches!(
            p.nth(1),
            IrTokenKind::IntLiteral | IrTokenKind::FloatLiteral
        )
    {
        p.bump_any();
    }
    p.bump_any();
    m.complete(p, NodeKind::Literal)
}

fn at_literal(p: &Parser) -> bool {
    matches!(
        p.peek(),
        IrTokenKind::IntLiteral
            | IrTokenKind::FloatLiteral
            | IrTokenKind::StringLiteral
            | IrTokenKind::CharLiteral
            | IrTokenKind::TrueBoolLiteral
            | IrTokenKind::FalseBoolLiteral
    ) || at_numeric_literal(p)
}

fn at_numeric_literal(p: &Parser) -> bool {
    matches!(
        p.peek(),
        IrTokenKind::IntLiteral | IrTokenKind::FloatLiteral
    ) || (matches!(p.peek(), IrTokenKind::Minus | IrTokenKind::Plus)
        && matches!(
            p.nth(1),
            IrTokenKind::IntLiteral | IrTokenKind::FloatLiteral
        ))
}

fn name_path(p: &mut Parser) {
    name(p);
    while p.eat(IrTokenKind::ColonColon) {
        name(p);
    }
}

/// Parse an op name for dialect dispatch — a string literal (`"x86.avx.fmadd"`)
/// or a dotted identifier (`arith.addi`, possibly with whitespace: `arith . addi`).
/// Bumps the tokens and returns the joined name + its first token. The name is
/// built in the parse-scoped bump (no global alloc) and is transient — it exists
/// only to reach a `DialectId` via `DialectRegistry::lookup`, then is dropped
/// with the arena at end of parse.
pub fn op_name<'bump>(p: &mut Parser<'_, '_, 'bump>) -> (&'bump str, TokenIndex) {
    let first = p.pos;

    // string-literal form — the entire name is one token
    if p.at(IrTokenKind::StringLiteral) {
        let s = p.alloc.alloc_str(&p.cur_text());
        p.bump_any();
        return (s, first);
    }

    // dotted-identifier form — joined into the scratch arena
    let mut s = bumpalo::collections::String::new_in(p.alloc);
    if p.at(IrTokenKind::Identifier) {
        s.push_str(&p.cur_text());
        p.bump_any();
        while p.at(IrTokenKind::Dot)
            && matches!(p.nth(1), IrTokenKind::Identifier | IrTokenKind::IntLiteral)
        {
            p.bump_any(); // .
            s.push('.');
            s.push_str(&p.cur_text());
            p.bump_any();
        }
    } else {
        p.err_expected("an op name");
    }
    (s.into_bump_str(), first)
}

pub fn value_list(p: &mut Parser) -> bool {
    // `%a, %b, %c` - comma separated and stops at the first non-%
    if !p.at(IrTokenKind::Percentage) {
        return false;
    }

    value_id(p);

    while p.eat(IrTokenKind::Comma) {
        value_id(p);
    }

    true
}

pub fn result_list(p: &mut Parser) {
    // `%a, %b =` — an optional result-binding prefix; present iff the line leads
    // with `%`. Wrapped in `ResultBindList` (children = `ValueId`).
    if !p.at(IrTokenKind::Percentage) {
        return;
    }
    let m = p.start();
    value_list(p);
    p.expect(IrTokenKind::Eq);
    m.complete(p, NodeKind::ResultBindList);
}

pub fn block_ref(p: &mut Parser) -> CompletedMarker {
    // ^bb or ^bb(%a, %b)
    let m = p.start();

    p.expect(IrTokenKind::Caret);
    p.expect(IrTokenKind::Identifier);

    if p.eat(IrTokenKind::LParen) {
        value_list(p);
        p.expect(IrTokenKind::RParen);
    }

    m.complete(p, NodeKind::BlockRef)
}

// MARK: Type

pub fn type_expr(p: &mut Parser) -> CompletedMarker {
    // `!` is OPTIONAL in a type position (this fn IS the type context — no mode
    // flag). `i32` == `!i32`. Other sigils stay explicit and switch OUT of type:
    // `%N` = a value (comptime size / value-as-type), `@F` = global / type-call.
    if p.at(IrTokenKind::Percentage) {
        return value_id(p);
    }

    let m = p.start();
    p.eat(IrTokenKind::Bang); // optional explicit type marker

    let kind = match p.peek() {
        // @Func(%T, %U)  or  !@Func(...) - comptime type-transformer call
        IrTokenKind::At => {
            p.bump_any();
            p.expect(IrTokenKind::Identifier);
            if p.at(IrTokenKind::LParen) {
                generic_args(p);
            }
            NodeKind::TypeCall
        }
        // (!T, !U) -> !V - function type
        IrTokenKind::LParen => {
            fn_type_params(p);
            p.expect(IrTokenKind::Arrow);
            type_expr(p);
            NodeKind::FuncType
        }
        // name / a.b.c / "quoted" / ::root::name (+ optional <args>/(args)) -
        // nominal / parametric
        IrTokenKind::Identifier | IrTokenKind::StringLiteral | IrTokenKind::ColonColon => {
            // Read the (dotted) type name. If a dialect owns it (`!llvm.ptr`), let
            // it parse the custom type body; otherwise fall back to generic args.
            let (tname, _) = if at_alias_path(p) {
                alias_path(p);
                ("", p.pos)
            } else {
                op_name(p)
            };
            let (owner, _) = resolve_dialect(p, &tname, ParseContext::TypeInner);
            let handled = owner
                .as_ref()
                .and_then(|d| d.as_cst_parser())
                .is_some_and(|cp| cp.parse_op(p, &tname, ParseContext::TypeInner));
            if !handled && (p.at(IrTokenKind::LAngle) || p.at(IrTokenKind::LParen)) {
                generic_args(p);
            }
            NodeKind::Type
        }
        _ => {
            p.err_expected("a type");
            NodeKind::Error
        }
    };

    m.complete(p, kind)
}

fn generic_args(p: &mut Parser) {
    let m = p.start();
    let close = if p.eat(IrTokenKind::LAngle) {
        IrTokenKind::RAngle
    } else {
        p.bump(IrTokenKind::LParen);
        IrTokenKind::RParen
    };

    if !p.at(close) {
        generic_arg(p);
        while p.eat(IrTokenKind::Comma) {
            generic_arg(p);
        }
    }

    p.expect(close);
    m.complete(p, NodeKind::GenericArgList);
}

fn generic_arg(p: &mut Parser) {
    // Default is a TYPE (bare ident / `!` / `@` / `(`); a VALUE carries its sigil:
    // `%n` operand, or `4` / `?` literal. So `array<i32, %N>`, `array<i32, 4>`.
    // A `#`-led attribute is a type-level attribute argument (an encoding), MLIR
    // `tensor<4xf32, #sparse>`.
    match p.peek() {
        IrTokenKind::Percentage => {
            value_id(p); // %n — value arg (size / dim / comptime)
        }
        IrTokenKind::Hash => {
            attr_value(p); // #{ ... } / #ref / #dialect.attr — type-level attribute
        }
        IrTokenKind::Question => {
            literal(p);
        }
        _ if at_numeric_literal(p) => {
            literal(p); // numeric value or `?` dynamic dim
        }
        _ => {
            type_expr(p); // bare ident / `!` / `@` / `(` -> a type (opt-`!`)
        }
    }
}

/// `(!T, !U)` — the parameter list of a function type (before `->`). Children
/// hang directly under the `FuncType` node.
fn fn_type_params(p: &mut Parser) {
    p.bump(IrTokenKind::LParen);
    if !p.at(IrTokenKind::RParen) {
        type_expr(p);
        while p.eat(IrTokenKind::Comma) {
            type_expr(p);
        }
    }
    p.expect(IrTokenKind::RParen);
}

pub fn type_sig(p: &mut Parser) {
    p.syntax_scope(type_signature_syntax, type_sig_inner);
}

fn type_sig_inner(p: &mut Parser) {
    // : T   |   : (T, T) -> T   |   : (T, T) -> (T, T)
    // Both sides accept a bare type or a parenthesised list, so the printer's
    // canonical `(in) -> (out)` form round-trips.
    let m = p.start();

    p.bump(IrTokenKind::Colon);
    type_seq(p);
    if p.eat(IrTokenKind::Arrow) {
        type_seq(p);
    }

    m.complete(p, NodeKind::TypeSign);
}

/// One side of a type signature, or a function/closure return: `(T, U, …)`
/// (possibly empty) or a bare `T`.
pub(crate) fn type_seq(p: &mut Parser) {
    if p.eat(IrTokenKind::LParen) {
        if !p.at(IrTokenKind::RParen) {
            type_expr(p);
            while p.eat(IrTokenKind::Comma) {
                type_expr(p);
            }
        }
        p.expect(IrTokenKind::RParen);
    } else {
        type_expr(p);
    }
}

// !MARK

// MARK: Attributes

pub fn attr_dict(p: &mut Parser) {
    p.syntax_scope(attr_dict_syntax, attr_dict_inner);
}

fn attr_dict_inner(p: &mut Parser) {
    // { k = v, ... }  or  #{ ... }
    let m = p.start();

    // optional '#'
    p.eat(IrTokenKind::Hash);
    p.expect(IrTokenKind::LBrace);

    while !p.at(IrTokenKind::RBrace) && !p.at_eof() {
        attr_entry(p);
        if !p.eat(IrTokenKind::Comma) {
            break;
        }
    }

    p.expect(IrTokenKind::RBrace);

    m.complete(p, NodeKind::AttrDict);
}

fn attr_entry(p: &mut Parser) {
    // { k = v }, { k } => { k = true }
    let m = p.start();

    attr_key(p);

    if p.eat(IrTokenKind::Eq) {
        attr_value(p);
    }
    m.complete(p, NodeKind::AttrEntry);
}

fn attr_key(p: &mut Parser) {
    let m = p.start();
    name(p);
    m.complete(p, NodeKind::AttrKey);
}

fn attr_value(p: &mut Parser) {
    let m = p.start();
    match p.peek() {
        _ if at_literal(p) => {
            literal(p);
        }
        // `%a` — a comptime value ref. NO arithmetic in attrs: to pass a computed
        // value, compute it with ops (`%c = …; jit.eval %c`) and reference `%c`;
        // const-folding then substitutes the constant.
        IrTokenKind::Percentage => {
            value_id(p);
        }
        IrTokenKind::Bang => {
            type_expr(p);
        }
        IrTokenKind::LBrace => {
            attr_dict(p);
        }
        IrTokenKind::LBracket => {
            attr_value_list(p, IrTokenKind::LBracket, IrTokenKind::RBracket);
        }
        IrTokenKind::LParen => {
            attr_value_list(p, IrTokenKind::LParen, IrTokenKind::RParen);
        }
        IrTokenKind::Identifier => {
            let (name, _) = op_name(p);
            if let (Some(dialect), _) = resolve_dialect(p, name, ParseContext::AttrValue) {
                if let Some(d) = dialect.as_cst_parser() {
                    if !d.parse_op(p, name, ParseContext::AttrValue) {
                        p.err_expected("a valid dialect attribute value");
                    }
                }
            }
        }
        IrTokenKind::Hash if p.nth_at(1, IrTokenKind::LBrace) => {
            attr_dict(p);
        }
        IrTokenKind::Hash => {
            let referenced_attr = p.start();
            p.bump_any();
            let (name, _) = if at_alias_path(p) {
                alias_path(p);
                ("", p.pos)
            } else {
                op_name(p)
            };
            if let (Some(dialect), _) = resolve_dialect(p, name, ParseContext::AttrValue) {
                if let Some(d) = dialect.as_cst_parser() {
                    if !d.parse_op(p, name, ParseContext::AttrValue) {
                        p.err_expected("a valid dialect attribute value");
                    }
                } else if p.at(IrTokenKind::LBrace) {
                    // A registered dialect without a bespoke CST parser uses
                    // the generic dictionary representation for its body.
                    attr_dict(p);
                }
                referenced_attr.complete(p, NodeKind::DialectAttr);
            } else {
                referenced_attr.complete(p, NodeKind::AttrRef);
            }
        }
        IrTokenKind::At => {
            global_ref(p);
        }
        _ => {
            p.err_recover("an attribute value", ATTR_VALUE_RECOVERY);
        }
    }
    m.complete(p, NodeKind::AttrValue);
}

fn attr_value_list(p: &mut Parser, open: IrTokenKind, close: IrTokenKind) {
    p.bump(open);
    while !p.at(close) && !p.at_eof() {
        attr_value(p);
        if !p.eat(IrTokenKind::Comma) {
            break;
        }
    }
    p.expect(close);
}

// !MARK

// MARK: Regions / Blocks

pub fn region(p: &mut Parser) {
    p.syntax_scope(region_syntax, region_inner);
}

fn region_inner(p: &mut Parser) {
    // { ^bb: op*  ^bb2: op* }
    let m = p.start();
    p.expect(IrTokenKind::LBrace);
    while !p.at(IrTokenKind::RBrace) && !p.at_eof() {
        block(p);
    }
    p.expect(IrTokenKind::RBrace);
    m.complete(p, NodeKind::Region);
}

fn block(p: &mut Parser) {
    let m = p.start();
    // `^bb(%a: !i32, %b: !f32):` - label + optional TYPED params, then `:`.
    if p.at(IrTokenKind::Caret) {
        block_label(p);
        if p.at(IrTokenKind::LParen) {
            block_arg_list(p);
        }
        p.expect(IrTokenKind::Colon);
    }

    while !p.at(IrTokenKind::RBrace) && !p.at(IrTokenKind::Caret) && !p.at_eof() {
        dialect::op(p, ParseContext::Op);
    }

    m.complete(p, NodeKind::Block);
}

/// `(%a: !i32, %b: !f32)` — typed parameters on a block DEFINITION. A sibling of
/// `block_label` under `Block`, NOT nested in the label. Distinct from
/// `block_ref`'s successor list `(%v1, %v2)`, which passes VALUES with no types.
fn block_arg_list(p: &mut Parser) {
    let m = p.start();
    p.bump(IrTokenKind::LParen);

    while !p.at(IrTokenKind::RParen) && !p.at_eof() {
        block_arg(p);
        if !p.eat(IrTokenKind::Comma) {
            break;
        }
    }

    p.expect(IrTokenKind::RParen);
    m.complete(p, NodeKind::BlockArgList);
}

/// `%a: !i32` — one typed block parameter.
fn block_arg(p: &mut Parser) {
    let m = p.start();
    value_id(p);
    p.expect(IrTokenKind::Colon);
    type_expr(p);
    m.complete(p, NodeKind::BlockArg);
}
// !MARK

// MARK: Location

/// True at a location annotation — bare `loc(` (NOT `#loc`).
pub fn at_loc(p: &Parser) -> bool {
    p.at(IrTokenKind::Identifier) && p.cur_text() == "loc" && p.nth_at(1, IrTokenKind::LParen)
}

/// `loc( <loc> )` — a source-location annotation (bare `loc`, not `#loc`).
/// Forms map to the Loc* node kinds (see kind.rs).
pub fn loc_annot(p: &mut Parser) {
    p.syntax_scope(location_syntax, loc_annot_inner);
}

fn loc_annot_inner(p: &mut Parser) {
    let m = p.start();
    p.expect_kw("loc");
    p.expect(IrTokenKind::LParen);
    loc(p);
    p.expect(IrTokenKind::RParen);
    m.complete(p, NodeKind::LocAnnot);
}

fn loc(p: &mut Parser) {
    match p.peek() {
        // "file":line:col  →  LocFile   |   "name"  →  LocName
        IrTokenKind::StringLiteral => {
            let m = p.start();
            p.bump_any(); // the string
            let kind = if p.eat(IrTokenKind::Colon) {
                p.eat(IrTokenKind::IntLiteral); // line
                if p.eat(IrTokenKind::Colon) {
                    p.eat(IrTokenKind::IntLiteral); // col
                }
                NodeKind::LocFile
            } else {
                NodeKind::LocName
            };
            m.complete(p, kind);
        }
        // unknown | callsite(…) | fused[…]  — keyword-led
        IrTokenKind::Identifier => match p.cur_text().into_owned().as_str() {
            "unknown" => {
                let m = p.start();
                p.bump_any();
                m.complete(p, NodeKind::LocUnknown);
            }
            "callsite" => loc_callsite(p),
            "fused" => loc_fused(p),
            _ => p.err_expected("a location"),
        },
        _ => p.err_expected("a location"),
    }
}

/// `callsite( <loc> at <loc> )`
fn loc_callsite(p: &mut Parser) {
    let m = p.start();
    p.bump_any(); // callsite
    p.expect(IrTokenKind::LParen);
    loc(p);
    p.expect_kw("at");
    loc(p);
    p.expect(IrTokenKind::RParen);
    m.complete(p, NodeKind::LocCallsite);
}

/// `fused[ <loc>, <loc>, … ]`
fn loc_fused(p: &mut Parser) {
    let m = p.start();
    p.bump_any(); // fused
    p.expect(IrTokenKind::LBracket);
    if !p.at(IrTokenKind::RBracket) {
        loc(p);
        while p.eat(IrTokenKind::Comma) {
            loc(p);
        }
    }
    p.expect(IrTokenKind::RBracket);
    m.complete(p, NodeKind::LocFused);
}
// !MARK

// MARK: Op tail

/// True at an attribute dict: `#{ … }` (always) or `{ key = … }` — told apart
/// from a region `{ ^bb: … }` / `{ op … }` by peeking for `ident =` after `{`.
pub fn at_attr_dict(p: &Parser) -> bool {
    (p.at(IrTokenKind::Hash) && p.nth_at(1, IrTokenKind::LBrace))
        || (p.at(IrTokenKind::LBrace)
            && p.nth_at(1, IrTokenKind::Identifier)
            && p.nth_at(2, IrTokenKind::Eq))
}

/// Shared trailing constructs of an op, in any order: an **attribute dict**, a
/// type signature (`: …`), regions, then an optional `;`. `allow_type_sig` /
/// `allow_regions` gate which forms the op accepts. The tail may be JUST an
/// attribute — `arith.addi %a, %b #{ fastmath }` — or attr + sig, etc.
pub fn op_tail(p: &mut Parser, mut allow_type_sig: bool, allow_regions: bool) {
    loop {
        if at_attr_dict(p) {
            attr_dict(p);
            continue;
        }
        if at_loc(p) {
            loc_annot(p); // `loc(...)` — universal, always accepted
            continue;
        }
        if allow_type_sig && p.at(IrTokenKind::Colon) {
            type_sig(p);
            allow_type_sig = false; // one signature only
            continue;
        }
        if allow_regions && p.at(IrTokenKind::LBrace) {
            region(p);
            continue;
        }
        break;
    }
    p.eat(IrTokenKind::Semi); // trailing `;` optional — ops are self-delimiting
}
// !MARK

// MARK: Generic op body

/// True at an operand starter: `%value`, `@global`, `!type`, or a literal. In
/// operand position (mixed value/type), the sigil is REQUIRED — a bare identifier
/// is never an operand (types here carry `!`, e.g. `type.const !i32`).
fn at_operand(p: &Parser) -> bool {
    matches!(
        p.peek(),
        IrTokenKind::Percentage
            | IrTokenKind::At
            | IrTokenKind::Bang
            | IrTokenKind::IntLiteral
            | IrTokenKind::FloatLiteral
            | IrTokenKind::StringLiteral
            | IrTokenKind::TrueBoolLiteral
            | IrTokenKind::FalseBoolLiteral
    )
}

/// One operand: a value `%v`, a global `@g`, a type `!T` (types ARE operands),
/// or an inline literal.
fn operand(p: &mut Parser) {
    match p.peek() {
        IrTokenKind::Percentage => {
            value_id(p);
        }
        IrTokenKind::At => {
            global_ref(p);
        }
        IrTokenKind::Bang => {
            type_expr(p);
        }
        _ => {
            literal(p); // int / float / string / bool
        }
    }
}

/// The operands of a generic op — MLIR-style `(%a, %b)` OR bare `%a, %b`, both
/// accepting value / global / type / literal operands. Produces an `OperandList`
/// (empty when the op has none). Called by `generic_op_body`.
pub fn operand_list(p: &mut Parser) {
    let m = p.start();
    if p.eat(IrTokenKind::LParen) {
        // parenthesized: `(%a, %b, ...)`
        if !p.at(IrTokenKind::RParen) {
            operand(p);
            while p.eat(IrTokenKind::Comma) {
                operand(p);
            }
        }
        p.expect(IrTokenKind::RParen);
    } else if at_operand(p) {
        // bare: `%a, %b, ...` — ends when the next item isn't an operand
        operand(p);
        while p.eat(IrTokenKind::Comma) {
            operand(p);
        }
    }
    // else: no operands (`op : !T`, `op { }`, `op;`)
    m.complete(p, NodeKind::OperandList);
}

/// The generic op body: operands (either syntax) then the shared tail. Used for
/// ops with no custom `parse_op` — unknown ops and plugin dialects that don't
/// provide one. Handles both `op %a, %b : !T` and `op(%a, %b) : !T`.
pub fn generic_op_body(p: &mut Parser) {
    operand_list(p);
    op_tail(p, true, true); // type sig + regions + attrs + loc + `;`
}
// !MARK

// MARK: Declaration helpers

/// Optional `public` / `private` / `nested` visibility on a declaration.
pub fn opt_visibility(p: &mut Parser) {
    if p.at(IrTokenKind::Identifier)
        && matches!(p.cur_text().as_ref(), "public" | "private" | "nested")
    {
        let m = p.start();
        p.bump_any();
        m.complete(p, NodeKind::Visibility);
    }
}

/// `(%a: !i32, %b: !const(!i32))` — a function / parametric-alias parameter list.
/// Comptime-ness rides the type (`!const(...)`), so a param is just `%name: type`.
pub fn param_list(p: &mut Parser) {
    let m = p.start();
    p.expect(IrTokenKind::LParen);
    while !p.at(IrTokenKind::RParen) && !p.at_eof() {
        param_item(p);
        if !p.eat(IrTokenKind::Comma) {
            break;
        }
    }
    p.expect(IrTokenKind::RParen);
    m.complete(p, NodeKind::ParamList);
}

/// `%name: !type` — one parameter.
fn param_item(p: &mut Parser) {
    let m = p.start();
    value_id(p);
    p.expect(IrTokenKind::Colon);
    type_expr(p);
    // Optional per-parameter attributes: `%a: !i32 #{ noalias }`.
    if at_attr_dict(p) {
        attr_dict(p);
    }
    m.complete(p, NodeKind::ParamItem);
}
// !MARK

pub(crate) fn resolve_dialect(
    p: &Parser,
    name: &str,
    ctx: ParseContext,
) -> (Option<ArcDialect>, DialectId) {
    let local = p.registry.lookup(name, ctx);
    if local.is_valid() {
        return (p.registry.get_dialect(local), local);
    }
    let global = p.ctx.dialects.read();
    let id = global.lookup(name, ctx);
    if id.is_valid() {
        (global.get_dialect(id), id)
    } else {
        (None, DialectId::INVALID)
    }
}

fn attr_dict_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.attr("#{")
                .plain("key")
                .punct(" = ")
                .plain("value")
                .punct(", ")
                .plain("flag")
                .attr("}")
        })
        .build()
}

fn type_signature_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.punct(": (")
                .ty("!input")
                .punct(", ...")
                .punct(") -> (")
                .ty("!output")
                .punct(", ...)")
        })
        .build()
}

fn location_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("loc")
                .punct("(")
                .string("\"file.dil\"")
                .punct(":")
                .number("line")
                .punct(":")
                .number("column")
                .punct(")")
        })
        .build()
}

fn region_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.punct("{ ")
                .block("^entry")
                .punct(": ")
                .plain("...")
                .punct(" }")
        })
        .build()
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::Arc;

    use dark_lang_common::{
        index::Index, lexer::source_manager::SourceManager, value_store::SharedValueStores,
    };
    use dark_lang_diagnostics::{
        basic::Diagnostic,
        consumer::{Consumer, StringConsumer},
        emitter::Emitter,
    };

    use crate::{
        lexer::{
            lex::{TokenizedBuffer, lex},
            tokens::IrTokenKind,
        },
        parser::{
            cst::{Cst, builder, kind::NodeKind, parser::Parser},
            ir::context::Context,
        },
    };

    fn lex_source(source: &str) -> (TokenizedBuffer, Arc<StringConsumer>, Arc<dyn Consumer>) {
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let store = Arc::new(SharedValueStores::new());
        let source = Arc::new(SourceManager::from_string(
            "<grammar-test>",
            source.to_owned(),
        ));
        (
            lex(
                store,
                source,
                consumer.clone(),
                dark_lang_diagnostics::code_registry(),
            ),
            capture,
            consumer,
        )
    }

    struct SinkConsumer;

    impl Consumer for SinkConsumer {
        fn consume(&self, _: Diagnostic) -> io::Result<()> {
            Ok(())
        }

        fn flush(&self) -> io::Result<()> {
            Ok(())
        }
    }

    fn lex_fuzz_source(source: &str) -> (TokenizedBuffer, Arc<dyn Consumer>) {
        let consumer: Arc<dyn Consumer> = Arc::new(SinkConsumer);
        let store = Arc::new(SharedValueStores::new());
        let source = Arc::new(SourceManager::from_string(
            "<grammar-fuzz>",
            source.to_owned(),
        ));
        (
            lex(
                store,
                source,
                consumer.clone(),
                dark_lang_diagnostics::code_registry(),
            ),
            consumer,
        )
    }

    fn parse_helper(
        source: &str,
        parse: impl FnOnce(&mut Parser<'_, '_, '_>),
    ) -> (Cst, String, bool) {
        let (buf, capture, consumer) = lex_source(source);
        let converter = dark_lang_common::lexer::token_buffer::TokenDiagnosticConverter::new(&buf);
        let emitter = Emitter::with_registry(
            &consumer,
            &converter,
            dark_lang_diagnostics::code_registry(),
        );
        let alloc = bumpalo::Bump::new();
        let mut parser = Parser::new(Arc::new(Context::new()), &buf, &emitter, &alloc);
        parser.bump_any(); // FileStart
        parse(&mut parser);
        assert!(parser.at_eof(), "helper left token {:?}", parser.peek());
        let had_error = parser.has_error;
        (builder::build(parser.finish()), capture.take(), had_error)
    }

    fn kinds(cst: &Cst) -> Vec<NodeKind> {
        cst.nodes.iter().map(|node| node.kind).collect()
    }

    #[test]
    fn module_cst_is_bounded_by_file_tokens() {
        let (buf, _, consumer) = lex_source("");
        let alloc = bumpalo::Bump::new();
        let (cst, had_error) = super::super::parse_cst(
            Arc::new(Context::new()),
            &buf,
            &consumer,
            dark_lang_diagnostics::code_registry(),
            &alloc,
        );

        assert!(!had_error);
        let root = cst.node(cst.root);
        assert_eq!(buf.get_kind(root.first_token), IrTokenKind::FileStart);
        assert_eq!(buf.get_kind(root.last_token), IrTokenKind::FileEnd);
    }

    #[test]
    fn literals_accept_both_signs() {
        for source in ["42", "+42", "-42", "+3.5", "-3.5"] {
            let (cst, diagnostics, had_error) = parse_helper(source, |p| {
                super::literal(p);
            });
            assert!(!had_error, "{source}: {diagnostics}");
            assert_eq!(kinds(&cst), [NodeKind::Literal]);
        }
    }

    #[test]
    fn reference_helpers_build_expected_nodes() {
        let cases: &[(&str, ParseHelper, NodeKind)] = &[
            ("%value.0", super::value_id, NodeKind::ValueId),
            ("@ns::item", super::global_ref, NodeKind::GlobalRef),
            ("field.0", super::name, NodeKind::Name),
            ("^entry", super::block_label, NodeKind::BlockLabel),
            ("^next(%a, %b)", super::block_ref, NodeKind::BlockRef),
        ];
        type ParseHelper = for<'a, 'buf, 'emit, 'bump> fn(
            &'a mut Parser<'buf, 'emit, 'bump>,
        )
            -> super::super::marker::CompletedMarker;
        for &(source, parse, expected) in cases {
            let (cst, diagnostics, had_error) = parse_helper(source, |p| {
                parse(p);
            });
            assert!(!had_error, "{source}: {diagnostics}");
            assert_eq!(cst.node(cst.root).kind, expected);
        }
    }

    #[test]
    fn type_helpers_cover_params_and_signed_generic_values() {
        for source in ["!i32", "!array<!i32, -4>", "(%T, !i32) -> !bool"] {
            let (cst, diagnostics, had_error) = parse_helper(source, |p| {
                super::type_expr(p);
            });
            assert!(!had_error, "{source}: {diagnostics}");
            assert!(
                kinds(&cst)
                    .iter()
                    .any(|kind| matches!(kind, NodeKind::Type | NodeKind::FuncType))
            );
        }
    }

    #[test]
    fn attributes_cover_aliases_refs_collections_and_types() {
        let source = "{ n = -1, p = +2.5, copy = #other, values = [-3, +4], ty = !i32, global = @g, ssa = %v }";
        let (cst, diagnostics, had_error) = parse_helper(source, super::attr_dict);
        assert!(!had_error, "{diagnostics}");
        let parsed = kinds(&cst);
        assert!(parsed.contains(&NodeKind::AttrDict));
        assert!(parsed.contains(&NodeKind::AttrRef));
        assert!(parsed.contains(&NodeKind::Type));
        assert!(parsed.contains(&NodeKind::GlobalRef));
        assert!(parsed.contains(&NodeKind::ValueId));
        assert_eq!(
            parsed
                .iter()
                .filter(|&&kind| kind == NodeKind::AttrEntry)
                .count(),
            7
        );

        for source in [
            "#answer = -42;",
            "#copy = #answer;",
            "#derived = extend(#answer) { extra = +1 };",
        ] {
            let (_, diagnostics, had_error) = parse_helper(source, super::attr_alias);
            assert!(!had_error, "{source}: {diagnostics}");
        }
    }

    #[test]
    fn type_alias_and_location_helpers_work() {
        let (_, diagnostics, had_error) = parse_helper(
            "!Pair(%T: !type, %N: !i32) = !tuple<%T, %N>;",
            super::attr_type,
        );
        assert!(!had_error, "{diagnostics}");

        for source in [
            "loc(unknown)",
            "loc(\"file.dil\":2:4)",
            "loc(callsite(unknown at \"callee\"))",
            "loc(fused[unknown, \"named\"])",
        ] {
            let (cst, diagnostics, had_error) = parse_helper(source, |p| super::loc_annot(p));
            assert!(!had_error, "{source}: {diagnostics}");
            assert!(kinds(&cst).contains(&NodeKind::LocAnnot));
        }
    }

    fn assert_cst_integrity(cst: &Cst, buf: &TokenizedBuffer) {
        assert!(!cst.nodes.is_empty());
        assert!(cst.root.index() < cst.nodes.len());
        for node in &cst.nodes {
            assert!(node.children_span.end() <= cst.children.len());
            assert!(node.children_span.start() <= node.children_span.end());
        }
        for child in &cst.children {
            match child {
                super::super::CstChild::Token(token) => {
                    assert!((token.value() as usize) < buf.token_infos.len());
                }
                super::super::CstChild::Node(node) => assert!(node.index() < cst.nodes.len()),
            }
        }
    }

    #[test]
    fn fuzz_grammar_terminates_and_builds_valid_cst() {
        const ATOMS: &[&str] = &[
            "#",
            "!",
            "%",
            "@",
            "^",
            "{",
            "}",
            "[",
            "]",
            "(",
            ")",
            "<",
            ">",
            ",",
            ":",
            "=",
            ";",
            "+",
            "-",
            ".",
            "::",
            "->",
            "name",
            "dialect.op",
            "true",
            "false",
            "0",
            "42",
            "3.5",
            "\"text\"",
            "loc",
            "unknown",
        ];

        let mut seed = 0x9e37_79b9_u32;
        for case in 0..128 {
            let len = (next(&mut seed) % 40 + 1) as usize;
            let mut source = String::new();
            for _ in 0..len {
                source.push_str(ATOMS[next(&mut seed) as usize % ATOMS.len()]);
                source.push(' ');
            }

            let (buf, consumer) = lex_fuzz_source(&source);
            let alloc = bumpalo::Bump::new();
            let (cst, _) = super::super::parse_cst(
                Arc::new(Context::new()),
                &buf,
                &consumer,
                dark_lang_diagnostics::code_registry(),
                &alloc,
            );
            assert_cst_integrity(&cst, &buf);
            assert_eq!(
                cst.node(cst.root).kind,
                NodeKind::Moduel,
                "fuzz case {case}: {source}"
            );
        }

        fn next(seed: &mut u32) -> u32 {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *seed
        }
    }

    // ── generic op body: both operand syntaxes ──────────────────────────────────

    fn count(cst: &Cst, kind: NodeKind) -> usize {
        kinds(cst).iter().filter(|k| **k == kind).count()
    }

    #[test]
    fn generic_op_body_bare_and_paren_operands() {
        for source in ["%a, %b : !i32", "(%a, %b) : !i32"] {
            let (cst, diag, err) = parse_helper(source, |p| super::generic_op_body(p));
            assert!(!err, "{source}: {diag}");
            let ks = kinds(&cst);
            assert!(ks.contains(&NodeKind::OperandList), "{source}");
            assert_eq!(count(&cst, NodeKind::ValueId), 2, "{source}");
            assert!(ks.contains(&NodeKind::TypeSign), "{source}");
        }
    }

    #[test]
    fn generic_op_body_mixed_operand_kinds() {
        // value, type, global, literal — every operand kind, incl. a TYPE operand.
        let (cst, diag, err) =
            parse_helper("%a, !i32, @g, 4 : !bool", |p| super::generic_op_body(p));
        assert!(!err, "{diag}");
        let ks = kinds(&cst);
        assert!(ks.contains(&NodeKind::ValueId), "{diag}");
        assert!(ks.contains(&NodeKind::Type), "type operand: {diag}");
        assert!(ks.contains(&NodeKind::GlobalRef), "{diag}");
        assert!(ks.contains(&NodeKind::Literal), "{diag}");
    }

    #[test]
    fn generic_op_body_type_operand_only() {
        // `type.const !i32` — the sole operand is a type.
        let (cst, diag, err) = parse_helper("!i32", |p| super::generic_op_body(p));
        assert!(!err, "{diag}");
        assert!(kinds(&cst).contains(&NodeKind::Type), "{diag}");
    }

    #[test]
    fn generic_op_body_no_operands() {
        let (cst, diag, err) = parse_helper(": !i32", |p| super::generic_op_body(p));
        assert!(!err, "{diag}");
        assert!(kinds(&cst).contains(&NodeKind::OperandList)); // present but empty
        assert_eq!(count(&cst, NodeKind::ValueId), 0);
    }

    // ── dialect dispatch: arith op ──────────────────────────────────────────────

    #[test]
    fn arith_op_dispatches_to_dialect() {
        let (cst, diag, err) = parse_helper("%r = arith.add %a, %b : !i32", |p| {
            crate::parser::dialects::register_builtins(&mut p.registry);
            crate::parser::cst::dialect::op(p, crate::parser::dialect::ParseContext::Op);
        });
        assert!(!err, "{diag}");
        let ks = kinds(&cst);
        assert!(ks.contains(&NodeKind::Op), "{diag}");
        assert!(ks.contains(&NodeKind::ResultBindList), "{diag}");
        // %r (result) + %a + %b
        assert_eq!(count(&cst, NodeKind::ValueId), 3, "{diag}");
    }

    #[test]
    fn generic_op_body_parses_region() {
        // The absent-plugin generic body handles a region body:
        // `%lb, %ub { ^body(%i: !index): }`  (operands then `op_tail` region).
        let (cst, diag, err) = parse_helper("%lb, %ub { ^body(%i: !index): }", |p| {
            super::generic_op_body(p)
        });
        assert!(!err, "{diag}");
        let ks = kinds(&cst);
        assert!(ks.contains(&NodeKind::OperandList), "operands: {diag}");
        assert!(ks.contains(&NodeKind::Region), "region: {diag}");
        assert!(ks.contains(&NodeKind::Block), "block: {diag}");
        assert!(ks.contains(&NodeKind::BlockArgList), "block args: {diag}");
    }

    fn parse_op_helper(
        source: &str,
        ctx: crate::parser::dialect::ParseContext,
    ) -> (Cst, String, bool) {
        parse_helper(source, move |p| {
            crate::parser::dialects::register_builtins(&mut p.registry);
            crate::parser::cst::dialect::op(p, ctx);
        })
    }

    #[test]
    fn func_def_parses() {
        use crate::parser::dialect::ParseContext;
        let (cst, diag, err) = parse_op_helper(
            "func.def public @f(%a: !i32, %b: !i32) -> !i32 { ^entry: }",
            ParseContext::ModuleItem,
        );
        assert!(!err, "{diag}");
        let ks = kinds(&cst);
        assert!(ks.contains(&NodeKind::Visibility), "vis: {diag}");
        assert!(ks.contains(&NodeKind::GlobalRef), "@name: {diag}");
        assert!(ks.contains(&NodeKind::ParamList), "params: {diag}");
        assert!(ks.contains(&NodeKind::ParamItem), "param: {diag}");
        assert!(ks.contains(&NodeKind::Region), "body: {diag}");
    }

    #[test]
    fn func_call_positional_symbol_then_operands() {
        use crate::parser::dialect::ParseContext;
        // @callee is a positional symbol; (%a, %b) the operands. The core never
        // hijacks the `(` because `@g` sits before it.
        let (cst, diag, err) = parse_op_helper(
            "%r = func.call @g(%a, %b) : (!i32, !i32) -> !i32",
            ParseContext::Op,
        );
        assert!(!err, "{diag}");
        let ks = kinds(&cst);
        assert!(ks.contains(&NodeKind::GlobalRef), "callee: {diag}");
        assert!(ks.contains(&NodeKind::OperandList), "args: {diag}");
        assert!(ks.contains(&NodeKind::TypeSign), "sig: {diag}");
    }

    #[test]
    fn ctrl_branches_parse() {
        use crate::parser::dialect::ParseContext;
        let cases = [
            ("ctrl.br ^bb(%a, %b)", NodeKind::BlockRef),
            ("ctrl.cond_br %c, ^t(%a), ^e(%b)", NodeKind::BlockRef),
            ("ctrl.ret %a : !i32", NodeKind::Op),
            ("ctrl.unreachable", NodeKind::Op),
        ];
        for (source, expect) in cases {
            let (cst, diag, err) = parse_op_helper(source, ParseContext::Op);
            assert!(!err, "{source}: {diag}");
            assert!(kinds(&cst).contains(&expect), "{source}: {diag}");
        }
    }

    #[test]
    fn arith_malformed_op_shows_syntax_help() {
        // `arith.add %a %b` (missing comma) → error carrying the op's proper form.
        let (buf, capture, consumer) = lex_source("%r = arith.add %a %b : !i32");
        let alloc = bumpalo::Bump::new();
        let (_cst, had_error) = super::super::parse_cst(
            Arc::new(Context::new()),
            &buf,
            &consumer,
            dark_lang_diagnostics::code_registry(),
            &alloc,
        );
        let diag = capture.take();
        assert!(had_error, "missing comma is an error");
        assert!(diag.contains("syntax:"), "syntax help shown: {diag}");
        assert!(
            diag.contains("arith.add %a, %b"),
            "shows the proper form: {diag}"
        );
    }

    #[test]
    fn malformed_op_tail_uses_the_tail_syntax_scope() {
        let cases = [
            (
                "%r = arith.add %a, %b : (!i32) -> (",
                ": (!input, ...) -> (!output, ...)",
            ),
            ("%r = arith.add %a, %b #{ fast = }", "#{key = value, flag}"),
        ];

        for (source, expected_help) in cases {
            let (buf, capture, consumer) = lex_source(source);
            let alloc = bumpalo::Bump::new();
            let (_cst, had_error) = super::super::parse_cst(
                Arc::new(Context::new()),
                &buf,
                &consumer,
                dark_lang_diagnostics::code_registry(),
                &alloc,
            );
            let diagnostics = capture.take();

            assert!(had_error, "tail is malformed: {source}");
            assert!(
                diagnostics.contains(expected_help),
                "focused tail help is shown for {source}: {diagnostics}"
            );
            assert!(
                !diagnostics.contains("arith.add %a, %b : !T"),
                "the nested tail scope shadows the outer op help: {diagnostics}"
            );
        }
    }

    #[test]
    fn present_dialect_owns_its_syntax_even_with_parens() {
        // arith PRESENT + `arith.add(...)` → arith's custom parser runs (it expects
        // bare operands, so the `(` is a malformed arith op). Presence decides,
        // NOT syntax — the core does not hijack `(`.
        let (_cst, _diag, err) = parse_helper("%r = arith.add(%a, %b) : !i32", |p| {
            crate::parser::dialects::register_builtins(&mut p.registry);
            crate::parser::cst::dialect::op(p, crate::parser::dialect::ParseContext::Op);
        });
        assert!(err, "arith owns its form; `(` is malformed for arith");
    }

    #[test]
    fn absent_plugin_op_parses_generically_both_forms() {
        // Plugin absent → core parses generically, lossless, in EITHER form.
        for source in [
            "%r = cool.matmul %a, %b : !i32",  // bare
            "%r = cool.matmul(%a, %b) : !i32", // MLIR-generic parens
        ] {
            let (cst, _diag, err) = parse_helper(source, |p| {
                crate::parser::cst::dialect::op(p, crate::parser::dialect::ParseContext::Op);
            });
            assert!(err, "{source}: absent plugin flags unknown op");
            assert!(
                kinds(&cst).contains(&NodeKind::OperandList),
                "{source}: operands kept"
            );
            assert_eq!(count(&cst, NodeKind::ValueId), 3, "{source}"); // %r, %a, %b
        }
    }

    // ── Pratt const/comptime expressions ────────────────────────────────────────

    fn parse_std_expr(p: &mut Parser) {
        super::super::expr_parser::parse_expr(p, &super::super::expr_parser::StdExpr, 0);
    }

    #[test]
    fn pratt_expr_arithmetic_and_grouping() {
        // `4 * 5 + (5 + 1)` — precedence (`*` before `+`) + a parenthesised group.
        let (cst, diag, err) = parse_helper("4 * 5 + (5 + 1)", parse_std_expr);
        assert!(!err, "{diag}");
        let ks = kinds(&cst);
        assert!(ks.contains(&NodeKind::InfixOp), "infix: {diag}");
        assert!(ks.contains(&NodeKind::Paren), "group: {diag}");
        assert!(ks.contains(&NodeKind::Literal), "{diag}");
    }

    #[test]
    fn pratt_expr_atoms_value_global_literal() {
        // `%a` is a comptime value ref; `@g` a global; plus bare literals / unary.
        for source in ["%a", "@g", "42", "%a + %b", "-3 * %n"] {
            let (_cst, diag, err) = parse_helper(source, parse_std_expr);
            assert!(!err, "{source}: {diag}");
        }
    }

    // ── dialect dispatch: custom type ───────────────────────────────────────────

    #[derive(Debug)]
    struct BoxDialect;

    impl crate::parser::dialect::IrDialect for BoxDialect {
        fn name(&self) -> &'static str {
            "test"
        }
        fn match_rules(&self) -> &'static [crate::parser::dialect::MatchRule] {
            &[crate::parser::dialect::MatchRule::Prefix("test.")]
        }
        fn as_cst_parser(&self) -> Option<&dyn crate::parser::cst::dialect::IrCstParser> {
            Some(self)
        }
    }

    impl crate::parser::cst::dialect::IrCstParser for BoxDialect {
        fn parse_op(
            &self,
            _p: &mut Parser,
            _op: &str,
            _ctx: crate::parser::dialect::ParseContext,
        ) -> bool {
            false
        }
        // `test.box<!T>` — custom type body.
        fn parse_type(&self, p: &mut Parser, _name: &str) -> bool {
            if p.at(IrTokenKind::LAngle) {
                p.bump(IrTokenKind::LAngle);
                super::type_expr(p);
                p.expect(IrTokenKind::RAngle);
            }
            true
        }
    }

    #[test]
    fn type_grammar_dispatches_to_dialect() {
        let (cst, diag, err) = parse_helper("!test.box<!i32>", |p| {
            p.registry.register(Arc::new(BoxDialect));
            super::type_expr(p);
        });
        assert!(!err, "{diag}");
        // outer Type (test.box) + inner Type (!i32 parsed by the dialect).
        assert_eq!(count(&cst, NodeKind::Type), 2, "{diag}");
    }

    #[test]
    fn type_grammar_falls_back_to_generic() {
        // no dialect owns `array` → generic `<args>` form.
        let (cst, diag, err) = parse_helper("!array<!i32, 4>", |p| {
            super::type_expr(p);
        });
        assert!(!err, "{diag}");
        let ks = kinds(&cst);
        assert!(ks.contains(&NodeKind::Type), "{diag}");
        assert!(ks.contains(&NodeKind::GenericArgList), "{diag}");
    }
}
