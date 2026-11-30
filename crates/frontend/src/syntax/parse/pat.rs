//! Pattern parsing: bindings, variants, struct/tuple patterns, literals/ranges, and or-patterns.

use dark_lang_common::pratt;

use super::expr::{Expr, TupleNames};
use super::{Parser, RANGE};
use crate::syntax::Tok;
use crate::syntax::tree::{NodeId, NodeKind as K};

impl Parser<'_> {
    pub(super) fn pattern(&mut self) -> NodeId {
        let m = self.mark();
        let p = self.pattern_one();
        if self.op_is(self.pos, self.w.bar) && !self.no_bar {
            while self.op_is(self.pos, self.w.bar) {
                self.bump();
                self.pattern_one();
            }
            return self.finish(m, K::PatOr);
        }
        p
    }

    pub(super) fn pattern_one(&mut self) -> NodeId {
        let m = self.mark();
        match self.kind() {
            Tok::Identifier if self.at_word(self.w.wildcard) => self.leaf(K::Wildcard),
            Tok::Identifier
                if self.w.is_mode(self.word_at(self.pos).expect("a word"))
                    && matches!(
                        self.kind_at(self.pos + 1),
                        Tok::Identifier | Tok::RawIdentifier
                    ) =>
            {
                self.leaf(K::Mode);
                self.name("a name to bind");
                self.finish(m, K::PatBind)
            }
            Tok::Identifier | Tok::RawIdentifier => {
                // `Shape.circle(r)`, `Point{ x }`, or a binder
                let upper = self
                    .text(self.pos)
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_uppercase);
                let next = self.kind_at(self.pos + 1);
                if upper && self.glued(self.pos + 1) && matches!(next, Tok::Dot | Tok::LBrace) {
                    self.path();
                    if self.at(Tok::LBrace) {
                        self.within(true, |p| {
                            p.list(|p| {
                                let fm = p.mark();
                                p.name("a field name");
                                if p.eat(Tok::Eq) {
                                    p.pattern();
                                } else {
                                    p.none();
                                }
                                p.finish(fm, K::PatField);
                            })
                        });
                        return self.finish(m, K::PatStruct);
                    }
                    self.variant_args();
                    return self.finish(m, K::PatVariant);
                }
                self.none();
                self.name("a name");
                self.finish(m, K::PatBind)
            }
            Tok::Dot => {
                // a variant of the scrutinee's type
                let im = self.mark();
                self.bump();
                if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier) {
                    self.bump();
                    self.finish(im, K::ImplicitMember);
                } else {
                    self.expected("a variant name after `.`");
                    self.finish(im, K::Error);
                }
                self.variant_args();
                self.finish(m, K::PatVariant)
            }
            Tok::LParen => {
                let mut names = TupleNames::default();
                self.within(true, |p| {
                    p.list(|p| {
                        let at = p.pos;
                        let named = matches!(p.kind(), Tok::Identifier | Tok::RawIdentifier)
                            && p.kind_at(p.pos + 1) == Tok::Eq;
                        if named {
                            // `x = p`: the element named `x`
                            let fm = p.mark();
                            p.leaf(K::Name);
                            p.bump();
                            p.pattern();
                            p.finish(fm, K::PatField);
                        } else {
                            p.pattern();
                        }
                        names.element(p, at, named);
                    })
                });
                self.finish(m, K::PatTuple)
            }
            Tok::IntLiteral
            | Tok::RealLiteral
            | Tok::StringLiteral
            | Tok::CharLiteral
            | Tok::TrueLiteral
            | Tok::FalseLiteral => {
                pratt::expr_bp(self, &Expr, RANGE);
                self.finish(m, K::PatValue)
            }
            Tok::Operator if self.op_is(self.pos, self.w.minus) || self.is_range_op(self.pos) => {
                pratt::expr_bp(self, &Expr, RANGE);
                self.finish(m, K::PatValue)
            }
            _ => self.unexpected("a pattern"),
        }
    }

    /// `(p, q)` after a variant, if any.
    fn variant_args(&mut self) {
        if self.at(Tok::LParen) && self.glued(self.pos) {
            self.within(true, |p| {
                p.list(|p| {
                    p.pattern();
                })
            });
        }
    }
}
