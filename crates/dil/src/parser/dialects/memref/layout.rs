//! The layout of a `memref`: `strided<[s0, s1], offset: o>`, the address of an element being
//! `aligned + offset + Σ index · stride`. A `?` is not known until the program runs and is read
//! from the descriptor. No layout means identity: row major, offset 0.
//!
//! ```text
//! memref<4x8xf32>                                        identity
//! memref<4x8xf32, strided<[16, 1], offset: 2>>           a window of a wider buffer
//! memref<?x?xf32, strided<[?, 1], offset: ?>>            what a subview of anything is
//! ```

use std::fmt;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::AttrConv,
        cst::{NodeId, dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue, context::Context, dumper::Writer, ids::AttrId, loc::TokenSpanIndex,
            module::Module,
        },
    },
};
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};

pub(crate) const NAME: &str = "strided";

/// The strides and the offset of a layout: `None` is a `?`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Layout {
    pub strides: Vec<Option<i64>>,
    pub offset: Option<i64>,
}

impl Layout {
    /// The layout in the attribute slot of a memref type; none for the identity.
    pub fn of(ctx: &Context, module: &Module, attrs: AttrId) -> Option<Layout> {
        let AttrValue::Dialect { name, body, .. } = ctx.get_attr(attrs)? else {
            return None;
        };
        if module.get_ident(*name) != NAME {
            return None;
        }
        Layout::from_body(ctx, module, *body)
    }

    pub fn from_body(ctx: &Context, module: &Module, body: AttrId) -> Option<Layout> {
        let AttrValue::Dict(items, _) = ctx.get_attr(body)? else {
            return None;
        };
        let get = |key: &str| {
            let key = module.attr_key(key);
            items
                .iter()
                .find(|(k, _)| *k == key)
                .and_then(|(_, v)| ctx.get_attr(*v))
        };
        let int = |v: &AttrValue| match v {
            AttrValue::Int(id, _) => module
                .get_int(*id)
                .and_then(|n| i64::try_from(n).ok())
                .map(Some),
            _ => Some(None),
        };
        let strides = match get("strides")? {
            AttrValue::List(items, _) => items.iter().map(int).collect::<Option<Vec<_>>>()?,
            _ => return None,
        };
        let offset = match get("offset") {
            Some(v) => int(v)?,
            None => Some(0),
        };
        Some(Layout { strides, offset })
    }
}

/// `<[2, ?], offset: 4>`
pub(super) fn parse(p: &mut Parser) -> CstParserResult {
    let m = p.start();
    if p.expect(LAngle) {
        p.scope(
            crate::parser::cst::parser::TokenSet::EMPTY.with(RAngle),
            |p| {
                if p.expect(LBracket) {
                    p.delimited(RBracket, Some(Comma), |p| {
                        if !p.eat(Question) {
                            p.expect(IntLiteral);
                        }
                    });
                }
                if p.eat(Comma) {
                    p.expect_kw("offset");
                    p.expect(Colon);
                    if !p.eat(Question) {
                        p.expect(IntLiteral);
                    }
                }
                p.recover(crate::parser::cst::parser::TokenSet::EMPTY);
            },
        );
        p.expect(RAngle);
    }
    m.complete(p, NodeKind::AttrDialect);
    CstParserResult::Success
}

/// The attribute from the tokens of the node `parse` made.
pub(super) fn convert(cx: &mut AttrConv<'_, '_>, node: NodeId) -> Option<AttrId> {
    let span = cx.cst().node(node).token;
    let (start, end) = (span.start_index().value(), span.end_index().value());
    let mut strides: Vec<AttrValue> = Vec::new();
    let mut offset: Option<AttrValue> = None;
    let (mut in_list, mut in_offset) = (false, false);
    for i in start..end {
        let t = TokenIndex::new(i);
        let buf = cx.buf();
        let value = match buf.get_kind(t) {
            LBracket => {
                in_list = true;
                continue;
            }
            RBracket => {
                in_list = false;
                continue;
            }
            Identifier if buf.get_token_text(t) == "offset" => {
                in_offset = true;
                continue;
            }
            Question => AttrValue::Unit(TokenSpanIndex::INVALID),
            IntLiteral => AttrValue::Int(buf.get_int_literal(t), TokenSpanIndex::INVALID),
            _ => continue,
        };
        if in_list {
            strides.push(value);
        } else if in_offset {
            offset = Some(value);
        }
    }
    let strides = cx.intern_attr(AttrValue::List(strides, TokenSpanIndex::INVALID));
    let mut items = vec![(cx.module().attr_key("strides"), strides)];
    if let Some(offset) = offset {
        items.push((cx.module().attr_key("offset"), cx.intern_attr(offset)));
    }
    let body = cx.intern_attr(AttrValue::Dict(items, TokenSpanIndex::INVALID));
    Some(cx.attr_with_body(NAME, body))
}

/// `strided<[2, ?], offset: 4>`
pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    body: AttrId,
) -> fmt::Result {
    let Some(layout) = Layout::from_body(ctx, module, body) else {
        return w.write_str(NAME);
    };
    let one = |v: &Option<i64>| v.map_or("?".to_owned(), |n| n.to_string());
    let strides: Vec<String> = layout.strides.iter().map(one).collect();
    w.write_str(&format!("{NAME}<[{}]", strides.join(", ")))?;
    if layout.offset != Some(0) {
        w.write_str(&format!(", offset: {}", one(&layout.offset)))?;
    }
    w.write_str(">")
}

/// The attribute of a layout, for a type made by a pass: `strided<[s0, s1], offset: o>` (a `None` is a `?`).
pub(crate) fn layout_attr(ctx: &Context, module: &Module, layout: &Layout) -> AttrId {
    let number = |n: Option<i64>| match n {
        Some(n) => AttrValue::Int(module.intern_int(i128::from(n)), TokenSpanIndex::INVALID),
        None => AttrValue::Unit(TokenSpanIndex::INVALID),
    };
    let strides = ctx.intern_attr(AttrValue::List(
        layout.strides.iter().map(|s| number(*s)).collect(),
        TokenSpanIndex::INVALID,
    ));
    let offset = ctx.intern_attr(number(layout.offset));
    let body = ctx.intern_attr(AttrValue::Dict(
        vec![
            (module.attr_key("strides"), strides),
            (module.attr_key("offset"), offset),
        ],
        TokenSpanIndex::INVALID,
    ));
    let id = ctx.registry.read().lookup(
        NAME,
        crate::parser::ir::dialect::dialect::ParseContext::TypeInner,
    );
    ctx.intern_attr(AttrValue::Dialect {
        name: module.intern_ident(NAME),
        id,
        body,
        payload: crate::parser::ir::dialect::ids::DialectPayload::INVALID,
    })
}
