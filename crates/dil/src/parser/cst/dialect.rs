use dark_lang_common::index::Index;

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        dialect::{IrDialect, ParseContext},
        dialect_reg::{ArcDialect, DialectId},
        op_flags::OpFlags,
    },
};

use super::{
    grammar::{self, op_name},
    marker::CompletedMarker,
    parser::{Parser, TokenSet},
};

const OP_RECOVERY: TokenSet =
    TokenSet::new(&[IrTokenKind::Semi, IrTokenKind::RBrace, IrTokenKind::Caret]);

bitflags::bitflags! {
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    pub struct Tail: u8 {
        const ATTR_DICT = 1 << 0;
        const TYPE_SIG  = 1 << 1;
        const REGIONS   = 1 << 2;
    }
}

pub trait IrCstParser: IrDialect {
    /// Parse the operand/attr body of `op` - cursor is AFTER the op name. `ctx`
    /// says WHERE we are (`ParseContext`) so one dialect can serve several
    /// grammar positions. Return false on unrecoverable error.
    fn parse_op(&self, p: &mut Parser, op: &str, ctx: ParseContext) -> bool;

    /// Parse a dialect-defined type body — cursor is AFTER the type name (`name`,
    /// e.g. `llvm.ptr`). Consume the type's custom syntax (`<...>`, etc.). Return
    /// `false` to fall back to the generic `!name<args>` form. Default: `false`
    /// (the dialect names the type but uses generic args).
    fn parse_type(&self, _p: &mut Parser, _name: &str) -> bool {
        false
    }

    /// Shared reusable tail - call at the end of `parse_op`. Loops over the
    /// optional trailing constructs, honoring which the op allows.
    fn op_tail(&self, p: &mut Parser, mut sig: Tail) {
        loop {
            if sig.contains(Tail::ATTR_DICT) && grammar::at_attr_dict(p) {
                grammar::attr_dict(p);
                continue;
            }
            if sig.contains(Tail::TYPE_SIG) && p.at(IrTokenKind::Colon) {
                grammar::type_sig(p);
                sig.remove(Tail::TYPE_SIG); // one signature only
                continue;
            }
            if grammar::at_loc(p) {
                grammar::loc_annot(p); // bare `loc(...)`, always accepted
                continue;
            }
            if sig.contains(Tail::REGIONS) && p.at(IrTokenKind::LBrace) {
                grammar::region(p);
                continue;
            }
            break;
        }

        // trailing `;` is OPTIONAL — ops are self-delimiting, so
        // the semicolon is just an accepted separator, never required
        p.eat(IrTokenKind::Semi);
    }
}

pub fn op(p: &mut Parser, ctx: ParseContext) -> CompletedMarker {
    let m = p.start();
    grammar::result_list(p);

    if !matches!(
        p.peek(),
        IrTokenKind::Identifier | IrTokenKind::StringLiteral
    ) {
        p.err_recover("an op name", OP_RECOVERY);
        p.eat(IrTokenKind::Semi);
        return m.complete(p, super::kind::NodeKind::Error);
    }

    let (name, name_tok) = op_name(p);
    p.op_name_token = name_tok;

    // Resolve the owning dialect: LOCAL registry first (dialects declared in this
    // module via `dialect @foo { … }`), then the GLOBAL registry in the context.
    let (flags, plugin_id) = {
        let (owner, id) = grammar::resolve_dialect(p, &name, ctx);

        // PRESENCE decides — not syntax. A present dialect owns its whole custom
        // form (incl. its own parens, e.g. `func.call @f(%a, %b)`); an ABSENT one
        // (or a registered dialect with no parser) is parsed generically by the
        // core. Plugin authors never write generic logic; the generic body is the
        // absent-plugin fallback.
        if let Some(cp) = owner.as_ref().and_then(|d| d.as_cst_parser()) {
            if !cp.parse_op(p, &name, ctx) {
                p.err_recover("malformed op", OP_RECOVERY);
            }
        } else if owner.is_some() {
            // registered dialect without a custom parser → generic body
            grammar::generic_op_body(p);
        } else {
            // no dialect owns it (plugin absent) → did-you-mean + generic (lossless)
            let dialect = name.split('.').next().unwrap_or(&name);
            let mut cands = p.registry.suggest(&name, 6);
            cands.extend(p.ctx.dialects.read().suggest(&name, 6));
            let refs: Vec<&str> = cands.iter().map(String::as_str).collect();
            p.emit_unknown_op(&name, name_tok, dialect, &refs);
            grammar::generic_op_body(p);
        }

        let flags = owner.as_ref().map_or(OpFlags::empty(), |d| d.flags(&name));
        (flags, id)
    };

    let op_kind = {
        let id = p
            .buf
            .value_store
            .write()
            .unwrap()
            .string_literals()
            .intern(name);

        if id.is_valid() {
            super::kind::OpKind::Resolved(id)
        } else {
            super::kind::OpKind::Plugin {
                op: id,
                dialect: plugin_id,
            }
        }
    };

    m.complete_op(p, super::kind::NodeKind::Op, op_kind, flags)
}
