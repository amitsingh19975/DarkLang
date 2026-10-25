use dark_lang_common::{
    concurrent_pool::ConcurrentPool, index::Index as _, lexer::token_buffer::TokenIndex,
    value_store::StringLiteralId,
};

use crate::{
    lexer::tokens::IrTokenKind,
    old_parser::{
        TokenizedBuffer,
        cst::{Cst, IrNodeIndex, NodeKind},
        ir::{attr::IrAttrValue, context::Context, ids::AttrId, module::IrModule},
        ir_op_conv::IrDialectConverter,
    },
};

use super::{AffineDialect, AffineExpr, AffineExprId, AffineMap, AffineStore};

// == IrDialectConverter
impl IrDialectConverter for AffineDialect {
    fn convert_attr_value(
        &self,
        node: IrNodeIndex,
        cst: &Cst,
        ctx: &Context,
        module: &mut IrModule,
    ) -> Option<IrAttrValue> {
        let cn = cst.node(node);
        if cn.kind != NodeKind::DialectAttr {
            return None;
        }

        let store = ctx.extension::<AffineStore>();
        let mut w = TokenWalker::new(
            &module.buf,
            module,
            &store.exprs,
            cn.first_token,
            cn.last_token,
        );

        // Token layout: `#` `affine` `.` `map` `(` dims `;` syms `)` `->` result
        w.eat_kind(IrTokenKind::Hash);
        // skip: affine . map
        while !w.at_end() && w.peek_kind() != IrTokenKind::LParen {
            w.advance();
        }

        let map = w.parse_affine_map()?;

        let id = store.maps.intern(map);

        let name = module.intern_string("affine.map");
        Some(IrAttrValue::Dialect {
            name,
            dialect: "affine",
            body: AttrId::INVALID,
            payload: id.value() as u64,
        })
    }
}

// == TokenWalker
struct TokenWalker<'a> {
    buf: &'a TokenizedBuffer,
    module: &'a IrModule,
    exprs: &'a ConcurrentPool<AffineExpr, AffineExprId>,
    pos: u32,
    end: u32,
}

impl<'a> TokenWalker<'a> {
    fn new(
        buf: &'a TokenizedBuffer,
        module: &'a IrModule,
        exprs: &'a ConcurrentPool<AffineExpr, AffineExprId>,
        start: TokenIndex,
        end: TokenIndex,
    ) -> Self {
        Self {
            buf,
            module,
            exprs,
            pos: start.value() as u32,
            end: end.value() as u32,
        }
    }

    fn at_end(&self) -> bool {
        self.pos > self.end
    }

    fn idx(&self) -> TokenIndex {
        TokenIndex::new(self.pos as i32)
    }

    fn peek_kind(&self) -> IrTokenKind {
        if self.at_end() {
            return IrTokenKind::FileStart;
        }
        self.buf.get_token_info(self.idx()).kind
    }

    fn advance(&mut self) {
        self.pos += 1;
    }

    fn eat_kind(&mut self, k: IrTokenKind) -> bool {
        if self.peek_kind() == k {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Intern current token text and advance.
    fn intern_and_advance(&mut self) -> StringLiteralId {
        let text = self.buf.get_token_text(self.idx());
        let id = self.module.intern_string(text.as_ref());
        self.advance();
        id
    }

    /// Intern an `AffineExpr` into the pool and return its id.
    fn intern_expr(&self, expr: AffineExpr) -> AffineExprId {
        self.exprs.intern(expr)
    }

    // == Map-level parsing
    /// Parse `(d0, d1; s0, s1) -> result_expr | (e0, e1, ...)`.
    /// Caller positioned at `(`.
    fn parse_affine_map(&mut self) -> Option<AffineMap> {
        let mut dim_ids: Vec<StringLiteralId> = Vec::new();
        let mut sym_ids: Vec<StringLiteralId> = Vec::new();

        // (d0, d1; s0, s1)
        if !self.eat_kind(IrTokenKind::LParen) {
            return None;
        }

        if self.peek_kind() != IrTokenKind::RParen {
            // Dims: identifiers until ';' or ')'
            if self.peek_kind() != IrTokenKind::Semi {
                while self.peek_kind() == IrTokenKind::Identifier {
                    dim_ids.push(self.intern_and_advance());
                    if self.peek_kind() == IrTokenKind::Semi
                        || self.peek_kind() == IrTokenKind::RParen
                    {
                        break;
                    }
                    self.eat_kind(IrTokenKind::Comma);
                }
            }

            // Optional symbols after ';'
            if self.eat_kind(IrTokenKind::Semi) {
                while self.peek_kind() == IrTokenKind::Identifier {
                    sym_ids.push(self.intern_and_advance());
                    if self.peek_kind() == IrTokenKind::RParen {
                        break;
                    }
                    self.eat_kind(IrTokenKind::Comma);
                }
            }
        }

        self.eat_kind(IrTokenKind::RParen);
        self.eat_kind(IrTokenKind::Arrow);

        // result_expr | (e0, e1, ...)
        let mut results: Vec<AffineExprId> = Vec::new();
        if self.eat_kind(IrTokenKind::LParen) {
            // multi-result
            while !self.at_end() && self.peek_kind() != IrTokenKind::RParen {
                let id = self.parse_expr(&dim_ids, &sym_ids)?;
                results.push(id);
                self.eat_kind(IrTokenKind::Comma);
            }
            self.eat_kind(IrTokenKind::RParen);
        } else {
            // single bare result
            let id = self.parse_expr(&dim_ids, &sym_ids)?;
            results.push(id);
        }

        Some(AffineMap {
            dims: dim_ids.len() as u32,
            symbols: sym_ids.len() as u32,
            results,
        })
    }

    // == Expression parsing (Pratt)
    fn parse_expr(
        &mut self,
        dims: &[StringLiteralId],
        syms: &[StringLiteralId],
    ) -> Option<AffineExprId> {
        self.parse_add(dims, syms)
    }

    fn parse_add(
        &mut self,
        dims: &[StringLiteralId],
        syms: &[StringLiteralId],
    ) -> Option<AffineExprId> {
        let mut lhs = self.parse_mul(dims, syms)?;
        loop {
            if self.eat_kind(IrTokenKind::Plus) {
                let rhs = self.parse_mul(dims, syms)?;
                lhs = self.intern_expr(AffineExpr::Add(lhs, rhs));
            } else if self.eat_kind(IrTokenKind::Minus) {
                let rhs = self.parse_mul(dims, syms)?;
                let neg_one = self.intern_expr(AffineExpr::Const(-1));
                let neg_rhs = self.intern_expr(AffineExpr::Mul(neg_one, rhs));
                lhs = self.intern_expr(AffineExpr::Add(lhs, neg_rhs));
            } else {
                break;
            }
        }
        Some(lhs)
    }

    fn parse_mul(
        &mut self,
        dims: &[StringLiteralId],
        syms: &[StringLiteralId],
    ) -> Option<AffineExprId> {
        let mut lhs = self.parse_unary(dims, syms)?;
        while self.eat_kind(IrTokenKind::Star) {
            let rhs = self.parse_unary(dims, syms)?;
            lhs = self.intern_expr(AffineExpr::Mul(lhs, rhs));
        }
        Some(lhs)
    }

    fn parse_unary(
        &mut self,
        dims: &[StringLiteralId],
        syms: &[StringLiteralId],
    ) -> Option<AffineExprId> {
        let negate = self.eat_kind(IrTokenKind::Minus);
        let expr = self.parse_postfix(dims, syms)?;
        if negate {
            let neg_one = self.intern_expr(AffineExpr::Const(-1));
            Some(self.intern_expr(AffineExpr::Mul(neg_one, expr)))
        } else {
            Some(expr)
        }
    }

    fn parse_postfix(
        &mut self,
        dims: &[StringLiteralId],
        syms: &[StringLiteralId],
    ) -> Option<AffineExprId> {
        let mut expr = self.parse_atom(dims, syms)?;
        loop {
            if self.peek_kind() == IrTokenKind::Identifier {
                match self.buf.get_token_text(self.idx()).as_ref() {
                    kw @ ("ceildiv" | "floordiv" | "mod") => {
                        let is_ceil = kw == "ceildiv";
                        let is_floor = kw == "floordiv";
                        self.advance();
                        let divisor = self.parse_int_literal()?;
                        expr = if is_ceil {
                            self.intern_expr(AffineExpr::CeilDiv(expr, divisor))
                        } else if is_floor {
                            self.intern_expr(AffineExpr::FloorDiv(expr, divisor))
                        } else {
                            self.intern_expr(AffineExpr::Mod(expr, divisor))
                        };
                        continue;
                    }
                    _ => {}
                }
            }
            break;
        }
        Some(expr)
    }

    fn parse_atom(
        &mut self,
        dims: &[StringLiteralId],
        syms: &[StringLiteralId],
    ) -> Option<AffineExprId> {
        match self.peek_kind() {
            IrTokenKind::IntLiteral => {
                let c = self.parse_int_literal()?;
                Some(self.intern_expr(AffineExpr::Const(c)))
            }
            IrTokenKind::Identifier => {
                let id = self.intern_and_advance();
                if let Some(i) = dims.iter().position(|d| *d == id) {
                    Some(self.intern_expr(AffineExpr::Dim(i as u32)))
                } else if let Some(i) = syms.iter().position(|s| *s == id) {
                    Some(self.intern_expr(AffineExpr::Symbol(i as u32)))
                } else {
                    None
                }
            }
            IrTokenKind::LParen => {
                self.advance();
                let expr = self.parse_expr(dims, syms)?;
                self.eat_kind(IrTokenKind::RParen);
                Some(expr)
            }
            _ => None,
        }
    }

    fn parse_int_literal(&mut self) -> Option<i64> {
        if self.peek_kind() != IrTokenKind::IntLiteral {
            return None;
        }
        let text = self.buf.get_token_text(self.idx());
        self.advance();
        text.parse::<i64>().ok()
    }
}
