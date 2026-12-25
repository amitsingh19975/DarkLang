//! Types, binders, functions, syntax items, IR regions/parameters, records, enums, and traits.

use std::sync::Arc;

use dark_lang_common::pratt;
use dark_lang_diagnostics::consumer::Consumer;

use super::expr::Expr;
use super::{NO_ASSIGN, Parser};
use crate::syntax::Tok;
use crate::syntax::tree::{NodeId, NodeKind as K};

impl Parser<'_> {
    // MARK: Types

    /// A type. There is no type sugar (section 5): a type is an expression (`Option(T)`, `Map(K, V)`, `in Allocator`,
    /// `A | B`), read where `=` ends it (a default follows), `{` ends it (a body follows), and in a closure's
    /// parameters `|` ends it. Two forms are a type's own: `fn(params) -> R`, a function type with no body, and
    /// `some Tr` in a result (section 20).
    pub(super) fn ty(&mut self) -> NodeId {
        self.ty_inner()
    }

    /// Whether token `i` starts a target type immediately following a mode binder (`$m T`) or mode ref (`m T`).
    /// Rejects `{`, glued `(`, and contextual keywords (`where`, `within`, `is`, `else`, `in`) so
    /// normal return types like `-> Point { ... }`, `-> Vec(T)`, and `-> Point where c` are never misparsed.
    fn starts_mode_target_type(&self, i: usize) -> bool {
        if i >= self.end || self.newline_before(i) {
            return false;
        }
        match self.kind_at(i) {
            Tok::Identifier => {
                let w = self.t.get_identifier(self.tok(i));
                w != self.w.where_
                    && w != self.w.pre
                    && w != self.w.post
                    && w != self.w.decreases
                    && w != self.w.increases
                    && w != self.w.within
                    && w != self.w.is
                    && w != self.w.else_
                    && w != self.w.in_
            }
            Tok::RawIdentifier | Tok::LBracket | Tok::Dollar => true,
            Tok::LParen => !self.glued(i),
            Tok::Operator => {
                self.glued(i + 1) && {
                    let txt = self.t.get_token_text(self.tok(i));
                    !txt.is_empty() && txt.bytes().all(|b| b == b'?' || b == b'*')
                }
            }
            _ => false,
        }
    }

    fn ty_inner(&mut self) -> NodeId {
        if self.at(Tok::Identifier)
            && self.w.is_mode(self.t.get_identifier(self.tok(self.pos)))
            && self.starts_expr(self.pos + 1)
            && !self.newline_before(self.pos + 1)
        {
            let m = self.mark();
            self.bump();
            self.ty_inner();
            return self.finish(m, K::WithMode);
        }
        // Mode binder in type position: `-> $m T` or `x: $m T`.
        if self.at(Tok::Dollar)
            && self.kind_at(self.pos + 1) == Tok::Identifier
            && self.starts_mode_target_type(self.pos + 2)
        {
            let m = self.mark();
            self.bump();
            self.bump();
            self.ty_inner();
            return self.finish(m, K::WithMode);
        }
        // `@contextless fn(...)`: the type of a function that is given no context
        let contextless = self.at(Tok::At)
            && self.kind_at(self.pos + 1) == Tok::Identifier
            && self.t.get_identifier(self.tok(self.pos + 1)) == self.w.contextless;
        if contextless || self.at_word(self.w.fn_) {
            let m = self.mark();
            if contextless {
                self.bump();
                self.bump();
                if !self.at_word(self.w.fn_) {
                    self.unexpected("`fn` after `@contextless` in a type");
                }
            }
            self.bump();
            let (is_thin, is_once) = if self.at(Tok::Dot) && self.glued(self.pos) {
                self.bump();
                if self.at_word(self.w.thin) {
                    self.bump();
                    (true, false)
                } else if self.at_word(self.w.once) {
                    self.bump();
                    (false, true)
                } else {
                    self.unexpected("`thin` or `once` after `fn.` in a function type");
                    (false, false)
                }
            } else {
                (false, false)
            };
            self.params(true);
            if self.eat(Tok::Arrow) {
                self.ty()
            } else {
                self.none()
            };
            let id = self.finish(m, K::FnType);
            // bit 0: `.thin`; bit 1: `@contextless`; bit 2: `.once`
            if let Some(flags) = std::num::NonZeroU32::new(
                u32::from(is_thin) | (u32::from(contextless) << 1) | (u32::from(is_once) << 2),
            ) {
                self.b.set_data(id, flags);
            }
            return id;
        }
        if self.at_word(self.w.some) {
            let m = self.mark();
            self.bump();
            self.ty_inner();
            return self.finish(m, K::SomeType);
        }
        // Bound mode reference in type position: `-> m T` or `-> mode T.Target`.
        if self.at(Tok::Identifier) && self.starts_mode_target_type(self.pos + 1) {
            let w = self.t.get_identifier(self.tok(self.pos));
            if w != self.w.struct_
                && w != self.w.enum_
                && w != self.w.union_
                && w != self.w.trait_
                && w != self.w.if_
                && w != self.w.unsafe_
                && w != self.w.return_
                && w != self.w.break_
                && w != self.w.continue_
                && w != self.w.defer
                && w != self.w.use_
                && w != self.w.using
            {
                let m = self.mark();
                self.bump();
                self.ty_inner();
                return self.finish(m, K::WithMode);
            }
        }
        let saved = std::mem::replace(&mut self.no_brace, true);
        let t = pratt::expr_bp(self, &Expr, NO_ASSIGN);
        self.no_brace = saved;
        t
    }

    /// One item of an enum's `from(...)` clause.
    fn from_item(&mut self) -> NodeId {
        if self.at(Tok::Dot) {
            let m = self.mark();
            self.bump();
            self.name("a provenance target after `.`");
            return self.finish(m, K::ImplicitMember);
        }
        let m = self.mark();
        let first = self.name("a name in `from(...)`");
        if self.at(Tok::Dot) && self.glued(self.pos) {
            self.bump();
            self.name("a field name after `.`");
            return self.finish(m, K::Field);
        }
        first
    }

    /// `$T`, `$$n`. A binder takes no bound here: in a parameter list the `:` is the parameter's type (`$T: Integer`),
    /// and elsewhere a bound is a `where` (`extend $T where Integer(T)`).
    pub(super) fn binder(&mut self) -> NodeId {
        let m = self.mark();
        self.bump();
        let kind = if self.at(Tok::Dollar) && self.glued(self.pos) {
            self.bump();
            K::BakeBinder
        } else {
            K::Binder
        };
        self.name("a name after `$`");
        self.finish(m, kind)
    }

    // MARK: Functions and records

    /// `fn(params) -> R where c { }`, `fn.ir(...) { IR }`, `= e`, or no body.
    pub(super) fn fn_(&mut self) -> NodeId {
        let m = self.mark();
        self.bump();
        // the parameters and the body: one scope
        self.open_scope();
        let (mut ir, mut syntax, mut ident) = (false, false, false);
        if self.at(Tok::Dot) && self.glued(self.pos) {
            let vm = self.mark();
            let mut first = true;
            while self.at(Tok::Dot) && self.glued(self.pos) {
                self.bump();
                ir |= first && self.at_word(self.w.ir);
                syntax |= first && self.at_word(self.w.syntax);
                ident |= first && self.at_word(self.w.ident);
                first = false;
                self.name("a flavour name");
            }
            self.finish(vm, K::Member);
        } else {
            self.none();
        }
        if ir {
            self.ir_params();
        } else if syntax {
            self.syntax_items();
        } else if ident {
            self.ident_params();
        } else {
            self.params(false);
        }
        if self.eat(Tok::Arrow) {
            self.ty();
        } else {
            self.none();
        }
        self.where_();
        if self.at(Tok::IrFnBegin) {
            self.ir_region();
        } else if (self.at_word(self.w.pre) || self.at_word(self.w.post) || self.at_word(self.w.decreases) || self.at_word(self.w.increases)) && !self.no_brace {
            if self.clauses_have_body() {
                self.clause_block();
            } else {
                self.none();
                self.bodiless_clauses();
            }
        } else if self.at(Tok::LBrace) && !self.no_brace {
            self.block();
        } else if self.at(Tok::Eq) && !self.no_brace {
            let bm = self.mark();
            self.bump();
            self.expr();
            self.finish(bm, K::ExprBody);
        } else {
            self.none();
        }
        self.close_scope();
        self.finish(m, K::Fn)
    }

    /// A form's items (section 9): `name: kind`, `.glued`, or one exact token (`else`, `#`, `->`, `"("`).
    fn syntax_items(&mut self) {
        let m = self.mark();
        if !self.at(Tok::LParen) {
            self.unexpected("`(` and the form's items");
            self.finish(m, K::SyntaxItems);
            return;
        }
        self.within(true, |p| {
            p.list(|p| {
                let im = p.mark();
                if matches!(p.kind(), Tok::Identifier | Tok::RawIdentifier)
                    && p.kind_at(p.pos + 1) == Tok::Colon
                {
                    // a capture: its kind is a compile-time expression
                    p.leaf(K::Name);
                    p.bump();
                    p.expr();
                } else if p.at(Tok::Dot) {
                    // `.glued`
                    p.primary();
                    p.none();
                } else if !p.at_end() && p.kind() != Tok::Comma {
                    // an exact token, as the lexer gave it
                    let kind = if p.at(Tok::StringLiteral) {
                        K::Str
                    } else {
                        K::Name
                    };
                    p.leaf(kind);
                    p.none();
                }
                p.finish(im, K::SyntaxItem);
            })
        });
        self.finish(m, K::SyntaxItems);
    }

    // MARK: IR text

    /// `%name`: a `%` and a name glued to it.
    pub(super) fn at_ssa(&self, at: usize) -> bool {
        self.op_is(at, self.w.percent)
            && matches!(self.kind_at(at + 1), Tok::Identifier | Tok::RawIdentifier | Tok::IntLiteral)
            && self.glued(at + 1)
    }

    /// `%name` (`.ssa`): an IR value's name.
    pub(super) fn ssa(&mut self) -> NodeId {
        let m = self.mark();
        if !self.at_ssa(self.pos) {
            self.expected("an IR value name (`%x`)");
            return self.finish(m, K::Error);
        }
        self.bump();
        self.bump();
        self.finish(m, K::Ssa)
    }

    /// `fn.ident`'s pattern items: string literals (`"i"`, `"x"`) and capture parameters (`$bits: usize`).
    fn ident_params(&mut self) {
        let m = self.mark();
        if !self.at(Tok::LParen) {
            self.unexpected("`(` and the identifier pattern");
            self.finish(m, K::Params);
            return;
        }
        self.within(true, |p| {
            p.list(|p| {
                if p.at(Tok::StringLiteral) {
                    p.leaf(K::Str);
                } else {
                    p.param(false);
                }
            })
        });
        self.finish(m, K::Params);
    }

    /// `fn.ir`'s parameters: `(%name: [mode] T, ...)` (section 7's `IrParam`).
    fn ir_params(&mut self) {
        let m = self.mark();
        if !self.at(Tok::LParen) {
            self.unexpected("`(` and the parameters");
            self.finish(m, K::Params);
            return;
        }
        self.within(true, |p| {
            p.list(|p| {
                if p.at(Tok::Dollar) {
                    p.param(false);
                } else {
                    p.ir_param();
                }
            })
        });
        self.finish(m, K::Params);
    }

    fn ir_param(&mut self) {
        let m = self.mark();
        self.ssa();
        if !self.eat(Tok::Colon) {
            self.expected("`:` and the parameter's type");
        }
        if let Some(w) = self.word_at(self.pos)
            && self.w.is_mode(w)
            && self.starts_expr(self.pos + 1)
        {
            self.leaf(K::Mode);
        } else {
            self.none();
        }
        self.ty();
        self.finish(m, K::IrParam);
    }

    /// `{ IR }` (`.irRegion`), an `fn.ir` body: the IR section the lexer made of it, parsed here by DIL's parser from
    /// its tokens where they are (its errors are this file's), and kept for lowering to convert (`Tree::ir`).
    pub(super) fn ir_region(&mut self) -> NodeId {
        let m = self.mark();
        if !matches!(self.kind(), Tok::IrFnBegin | Tok::IrSnippetBegin) {
            self.expected("an IR body (`{ ... }`)");
            return self.finish(m, K::Error);
        }
        let open = self.tok(self.pos + 1);
        let close = self.closer(self.pos);
        while self.pos <= close {
            self.bump();
        }
        let id = self.finish(m, K::IrBody);
        let consumer: Arc<dyn Consumer> = self.consumer.clone();
        let ir_alloc = self.ir_alloc.get_or_insert_with(dark_lang_adt::sync_bump::SyncBump::new);
        let out = dark_lang_dil::parser::cst::parse_region_cst(
            self.cx.vm.context().clone(),
            self.t,
            open,
            &consumer,
            self.cx.codes.clone(),
            ir_alloc,
        );
        if !out.has_error {
            self.ir.push((id, out.cst));
        }
        id
    }

    /// `(a: T, inout self, ...rest: T, $T: type, x: i32 = 1)`; in a function type (`in_type`) a parameter may be only
    /// its type: `fn(i32, Ptr(u8)) -> R`.
    pub(super) fn params(&mut self, in_type: bool) {
        let m = self.mark();
        if !self.at(Tok::LParen) {
            self.unexpected("`(` and the parameters");
            self.finish(m, K::Params);
            return;
        }
        self.within(true, |p| p.list(|p| p.param(in_type)));
        self.finish(m, K::Params);
    }

    fn param(&mut self, in_type: bool) {
        let m = self.mark();
        if self.at(Tok::At) || self.at_meta_attrs() {
            self.attrs();
        } else {
            self.none();
        }
        // Parameter mode prefix:
        // - fixed mode (`in self`, `inout x: T`, `move x: T`)
        // - mode binder (`$m self`, `$m x: T`)
        // - bound mode reference (`mode self`, `m x: T`)
        if let Some(w) = self.word_at(self.pos)
            && self.w.is_mode(w)
            && matches!(
                self.kind_at(self.pos + 1),
                Tok::Identifier | Tok::RawIdentifier | Tok::Operator | Tok::LBracket
            )
        {
            self.leaf(K::Mode);
        } else if self.at(Tok::Dollar)
            && self.kind_at(self.pos + 1) == Tok::Identifier
            && matches!(self.kind_at(self.pos + 2), Tok::Identifier | Tok::RawIdentifier)
            && !self.newline_before(self.pos + 2)
        {
            let mm = self.mark();
            self.bump();
            self.bump();
            self.finish(mm, K::Mode);
        } else if let Some(w) = self.word_at(self.pos)
            && w != self.w.some
            && w != self.w.fn_
            && w != self.w.using
            && matches!(self.kind_at(self.pos + 1), Tok::Identifier | Tok::RawIdentifier)
            && !self.newline_before(self.pos + 1)
            && (self.kind_at(self.pos + 2) == Tok::Colon
                || self.word_at(self.pos + 1) == Some(self.w.self_))
        {
            self.leaf(K::Mode);
        } else {
            self.none();
        }
        let mut kind = K::Param;
        if self.op_is(self.pos, self.w.dot_dot) {
            self.bump();
            kind = K::ParamSplice;
        } else if self.op_is(self.pos, self.w.ellipsis) {
            self.bump();
            kind = K::VariadicParam;
            // Fixed-arity variadic `...[N] xs: T`, inferred `...[$N] xs: T`, or anonymous inferred `...[_] xs: T` (slot 2 of `VariadicParam`).
            if self.at(Tok::LBracket) {
                self.within(true, |p| {
                    if p.at(Tok::Dollar) {
                        p.binder();
                    } else if p.at_word(p.w.wildcard) && p.pos + 1 == p.end {
                        p.leaf(K::Wildcard);
                    } else {
                        p.expr();
                    }
                });
            } else {
                self.none();
            }
        }
        let named = matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier)
            && self.kind_at(self.pos + 1) == Tok::Colon;
        // Compile-time value / tag parameter (`fn(a: i32, 3)`, `fn(a: i32, "hello")`, `fn(self, $U: type, .try)`).
        if !in_type && kind == K::Param {
            let is_val_match = matches!(
                self.kind(),
                Tok::IntLiteral | Tok::StringLiteral | Tok::CharLiteral | Tok::TrueLiteral | Tok::FalseLiteral
            ) || (self.at(Tok::Dot)
                && matches!(self.kind_at(self.pos + 1), Tok::Identifier | Tok::RawIdentifier))
                || (self.op_is(self.pos, self.w.minus) && self.kind_at(self.pos + 1) == Tok::IntLiteral);
            if is_val_match {
                match self.kind() {
                    Tok::IntLiteral => {
                        self.literal(K::Int);
                    }
                    Tok::Operator => {
                        let um = self.mark();
                        self.bump();
                        self.literal(K::Int);
                        self.finish(um, K::Prefix);
                    }
                    Tok::StringLiteral => {
                        self.leaf(K::Str);
                    }
                    Tok::CharLiteral => {
                        self.leaf(K::Char);
                    }
                    Tok::TrueLiteral | Tok::FalseLiteral => {
                        self.leaf(K::Bool);
                    }
                    Tok::Dot => {
                        let dm = self.mark();
                        self.bump();
                        self.bump();
                        self.finish(dm, K::ImplicitMember);
                    }
                    _ => unreachable!(),
                }
                self.none();
                self.none();
                self.finish(m, kind);
                return;
            }
        }
        // `..fieldsOf(X)`: a schema's fields as parameters of their own names (no pack to name): (.., None, schema, None)
        if !in_type && kind == K::ParamSplice && !named && !self.at(Tok::Dollar) {
            self.none();
            self.ty();
            self.none();
            self.finish(m, kind);
            return;
        }
        let unnamed_type_start = matches!(self.kind(), Tok::LBracket | Tok::Operator | Tok::LParen);
        if (in_type || unnamed_type_start) && !named && !self.at(Tok::Dollar) {
            // a function type's unnamed parameter: (.., None, type, None)
            self.none();
            self.ty();
            self.none();
            self.finish(m, kind);
            return;
        }
        if self.at(Tok::Dollar) {
            // `$T: type`, `$N: usize`, `$$n: i32`: the binder, then the parameter's type
            self.binder();
        } else {
            self.name("a parameter name");
        }
        if self.eat(Tok::Colon) {
            self.ty();
        } else if self.at_word(self.w.from)
            && self.kind_at(self.pos + 1) == Tok::LParen
            && !self.newline_before(self.pos)
        {
            let fm = self.mark();
            self.none();
            self.bump();
            self.within(true, |p| {
                p.list(|p| {
                    p.from_item();
                });
            });
            self.finish(fm, K::WithFrom);
        } else {
            self.none();
        }
        if self.at_word(self.w.where_) {
            self.where_();
        }
        if self.eat(Tok::Eq) {
            self.expr();
        } else {
            self.none();
        }
        self.finish(m, kind);
    }

    /// `.variant` (`.opaque`, `.comptime`) and `($T: type, ...)` after `struct`, `enum`, `union`, `trait`:
    /// `struct.opaque`, `struct.comptime($R: type) { }`, `struct($T: type) { }`.
    /// The slots are (variant `Member` | None, `Repr` | None).
    fn variant_and_params(&mut self) {
        if self.at(Tok::Dot) && self.glued(self.pos) {
            let vm = self.mark();
            self.bump();
            self.name("a variant name");
            self.finish(vm, K::Member);
        } else {
            self.none();
        }
        self.generic_params();
    }

    /// `($T: type, $N: usize = 1)`, or a `None`.
    fn generic_params(&mut self) {
        if self.at(Tok::LParen) && self.glued(self.pos) {
            let m = self.mark();
            self.within(true, |p| {
                p.list(|p| {
                    p.param(false);
                })
            });
            self.finish(m, K::Repr);
        } else {
            self.none();
        }
    }

    /// `struct($T: type): ~Copy, Pinned { fields }`, `union { fields }`; `struct.opaque` has no body.
    /// Slots: (variant | None, `Repr` | None, `Supers` | None, fields...).
    pub(super) fn record(&mut self, kind: K) -> NodeId {
        let m = self.mark();
        self.bump();
        self.variant_and_params();
        self.supers();
        if self.at(Tok::LBrace) && !self.no_brace {
            self.within(false, |p| p.lines(|p| p.field()));
        }
        self.finish(m, kind)
    }

    /// `[attrs] name: T = default`, `$name: T`, `using name: T`
    fn field(&mut self) {
        let m = self.mark();
        if self.at(Tok::At) || self.at_meta_attrs() {
            self.attrs();
        } else {
            self.none();
        }
        if self.op_is(self.pos, self.w.dot_dot) {
            self.bump();
            self.expr();
            self.finish(m, K::FieldSplice);
            return;
        }
        let mut kind = K::Field;
        if self.at_word(self.w.using) {
            self.bump();
            if self.at_word(self.w.struct_) || self.at_word(self.w.union_) {
                let rec_kind = if self.at_word(self.w.union_) { K::Union } else { K::Struct };
                self.none();
                self.record(rec_kind);
                self.none();
                self.finish(m, K::UsingField);
                return;
            }
            kind = K::UsingField;
        } else if self.at(Tok::Dollar) {
            self.bump();
            kind = K::CtField;
        }
        self.name("a field name");
        if self.expect(Tok::Colon, "`:` and the field's type") {
            self.ty();
        } else {
            self.none();
        }
        if self.eat(Tok::Eq) {
            self.expr();
        } else {
            self.none();
        }
        self.finish(m, kind);
    }

    /// `enum($T: type): u8, ~Copy { a, b(T), c = 3 }`: (variant | None, `Repr` | None, `Supers` | `WithFrom` | None, variants...).
    pub(super) fn enum_(&mut self) -> NodeId {
        let m = self.mark();
        self.bump();
        self.variant_and_params();
        if self.at(Tok::Colon) {
            self.supers();
        } else if self.at_word(self.w.from)
            && self.kind_at(self.pos + 1) == Tok::LParen
            && !self.newline_before(self.pos)
        {
            let fm = self.mark();
            self.none();
            self.bump();
            self.within(true, |p| {
                p.list(|p| {
                    p.from_item();
                });
            });
            self.finish(fm, K::WithFrom);
        } else {
            self.none();
        }
        if self.at(Tok::LBrace) {
            self.within(false, |p| {
                p.lines(|p| {
                    let vm = p.mark();
                    if p.at(Tok::At) {
                        p.attrs();
                    } else {
                        p.none();
                    }
                    p.name("a variant name");
                    if p.at(Tok::LParen) && p.glued(p.pos) {
                        let pm = p.mark();
                        p.within(true, |p| {
                            p.list(|p| {
                                p.ty();
                            })
                        });
                        p.finish(pm, K::Tuple);
                    } else {
                        p.none();
                    }
                    if p.eat(Tok::Eq) {
                        p.expr();
                    } else {
                        p.none();
                    }
                    p.finish(vm, K::Variant);
                })
            });
        }
        self.finish(m, K::Enum)
    }

    /// `trait($T: type): Eq, Hash where c { members }`: (variant | None, `Repr` | None, `Supers` | None, where | None, members...).
    pub(super) fn trait_(&mut self) -> NodeId {
        let m = self.mark();
        self.bump();
        self.variant_and_params();
        self.supers();
        self.where_();
        if self.at(Tok::LBrace) {
            self.within(false, |p| p.statements());
        }
        self.finish(m, K::Trait)
    }
}
