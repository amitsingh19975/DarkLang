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
            Tok::Hash
                if self.kind_at(self.pos + 1) == Tok::Identifier
                    && self.word_at(self.pos + 1) == Some(self.w.insert)
                    && self.kind_at(self.pos + 2) == Tok::LParen
                    && self.glued(self.pos + 2) =>
            {
                self.bump();
                self.bump();
                self.within(true, |p| {
                    p.expr();
                });
                self.finish(m, K::Insert)
            }
            Tok::Identifier if self.at_word(self.w.wildcard) => self.leaf(K::Wildcard),
            Tok::Operator
                if self.op_is(self.pos, self.w.amp)
                    && matches!(
                        self.kind_at(self.pos + 1),
                        Tok::Identifier | Tok::RawIdentifier
                    ) =>
            {
                self.leaf(K::Mode);
                self.name("a name to bind");
                self.finish(m, K::PatBind)
            }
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
                // `Shape.circle(r)`, `Point.{ x }`, `m.Point.{ x }`, or a binder `x`
                if self.glued(self.pos + 1) && self.kind_at(self.pos + 1) == Tok::Dot {
                    let pm = self.mark();
                    self.name("a name");
                    while self.at(Tok::Dot)
                        && self.glued(self.pos)
                        && !(self.kind_at(self.pos + 1) == Tok::LBrace && self.glued(self.pos + 1))
                    {
                        self.bump();
                        self.name("a name after `.`");
                        self.finish(pm, K::Member);
                    }
                    if self.at(Tok::Dot)
                        && self.glued(self.pos)
                        && self.kind_at(self.pos + 1) == Tok::LBrace
                        && self.glued(self.pos + 1)
                    {
                        self.bump();
                        self.pat_struct_fields();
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
                // `.{ x = 0, y }`: implicit struct pattern, or `.some(p)`: variant of the scrutinee's type
                if self.kind_at(self.pos + 1) == Tok::LBrace && self.glued(self.pos + 1) {
                    self.bump();
                    self.none();
                    self.pat_struct_fields();
                    return self.finish(m, K::PatStruct);
                }
                let im = self.mark();
                self.bump();
                if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier) {
                    self.bump();
                    self.finish(im, K::ImplicitMember);
                } else {
                    self.expected("a variant name or `{` after `.`");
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
            Tok::LBracket => {
                self.within(true, |p| {
                    p.list(|p| {
                        p.pattern();
                    })
                });
                self.finish(m, K::PatArray)
            }
            Tok::IntLiteral
            | Tok::RealLiteral
            | Tok::StringLiteral
            | Tok::CharLiteral
            | Tok::TrueLiteral
            | Tok::FalseLiteral => {
                let saved = self.no_bar;
                self.no_bar = true;
                pratt::expr_bp(self, &Expr, RANGE);
                self.no_bar = saved;
                self.finish(m, K::PatValue)
            }
            Tok::Operator if self.op_is(self.pos, self.w.minus) || self.is_range_op(self.pos) => {
                let saved = self.no_bar;
                self.no_bar = true;
                pratt::expr_bp(self, &Expr, RANGE);
                self.no_bar = saved;
                self.finish(m, K::PatValue)
            }
            _ => self.unexpected("a pattern"),
        }
    }

    /// `(p, q)` after a variant, if any.
    /// `{ x = 0, y }`: fields of a struct pattern (`Point.{ x = 0, y }` or `.{ x = 0, y }`).
    fn pat_struct_fields(&mut self) {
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
    }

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
