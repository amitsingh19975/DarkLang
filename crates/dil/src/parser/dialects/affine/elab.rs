//! CST → store: turn a parsed `affine.map<…>` / `affine.set<…>` into interned ids.
//!
//! Names in the signature are arbitrary identifiers (`(i, j)[n] -> (i + n)`); they are
//! numbered by position, so the result prints canonically as `d0` / `s0`.

use std::fmt;

use ahash::HashMap;
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};

use super::{
    expr::{AffineError, AffineExprId, AffineMapId, AffineSetId},
    store::AffineStore,
};
use crate::{
    lexer::{lex::TokenizedBuffer, tokens::IrTokenKind},
    parser::cst::{Cst, CstChild, NodeId, node::NodeKind},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineAttr {
    Map(AffineMapId),
    Set(AffineSetId),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElabErrorKind {
    /// The CST contains `Error` nodes or is not shaped like parser output.
    Malformed,
    UnknownName(String),
    DuplicateName(String),
    BadNumber(String),
    Affine(AffineError),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElabError {
    pub kind: ElabErrorKind,
    /// First token of the offending construct.
    pub at: TokenIndex,
}

impl fmt::Display for ElabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            ElabErrorKind::Malformed => write!(f, "malformed affine syntax"),
            ElabErrorKind::UnknownName(n) => {
                write!(
                    f,
                    "`{n}` is not a dimension or symbol of this affine expression"
                )
            }
            ElabErrorKind::DuplicateName(n) => write!(f, "`{n}` is declared more than once"),
            ElabErrorKind::BadNumber(n) => write!(f, "`{n}` is not a valid 64-bit integer"),
            ElabErrorKind::Affine(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for ElabError {}

type Result<T> = std::result::Result<T, ElabError>;

/// Elaborate an `AttrValue` node holding `affine.map<…>` or `affine.set<…>`.
pub fn elaborate_attr(
    cst: &Cst,
    buf: &TokenizedBuffer,
    store: &AffineStore,
    attr_value: NodeId,
) -> Result<AffineAttr> {
    let elab = Elab { cst, buf, store };
    let (name, body) = elab.split_attr(attr_value)?;
    match name.as_str() {
        "affine.map" => elab.map(body).map(AffineAttr::Map),
        "affine.set" => elab.set(body).map(AffineAttr::Set),
        _ => Err(elab.err(ElabErrorKind::Malformed, attr_value)),
    }
}

struct Elab<'a> {
    cst: &'a Cst,
    buf: &'a TokenizedBuffer,
    store: &'a AffineStore,
}

/// Names declared by the signature, numbered by position.
struct Scope {
    names: HashMap<String, AffineExprId>,
    dims: u32,
    symbols: u32,
}

impl Elab<'_> {
    fn err(&self, kind: ElabErrorKind, node: NodeId) -> ElabError {
        ElabError {
            kind,
            at: self.cst.node(node).token.start_index(),
        }
    }

    fn nodes(&self, id: NodeId) -> Vec<NodeId> {
        self.cst
            .children_of(id)
            .iter()
            .filter_map(|c| match c {
                CstChild::Node(n) => Some(n),
                CstChild::Token(_) => None,
            })
            .collect()
    }

    fn tokens(&self, id: NodeId) -> Vec<TokenIndex> {
        self.cst
            .children_of(id)
            .iter()
            .filter_map(|c| match c {
                CstChild::Token(t) => Some(t),
                CstChild::Node(_) => None,
            })
            .collect()
    }

    fn text(&self, t: TokenIndex) -> String {
        self.buf.get_token_text(t).into_owned()
    }

    fn kind(&self, id: NodeId) -> NodeKind {
        self.cst.node(id).kind
    }

    /// `AttrValue [Name, AttrDialect]` → (`"affine.map"`, the `AttrDialect` node).
    fn split_attr(&self, attr_value: NodeId) -> Result<(String, NodeId)> {
        let kids = self.nodes(attr_value);
        let (Some(&name), Some(&body)) = (
            kids.iter().find(|&&n| self.kind(n) == NodeKind::Name),
            kids.iter()
                .find(|&&n| self.kind(n) == NodeKind::AttrDialect),
        ) else {
            return Err(self.err(ElabErrorKind::Malformed, attr_value));
        };
        let name: String = self
            .tokens(name)
            .into_iter()
            .map(|t| self.text(t))
            .collect();
        Ok((name, body))
    }

    /// Dimension and symbol lists. Returns the scope and the remaining `ExprList` nodes.
    fn signature(&self, body: NodeId) -> Result<(Scope, Vec<NodeId>)> {
        let mut lists = self.nodes(body).into_iter();
        let malformed = || self.err(ElabErrorKind::Malformed, body);

        let dims = lists.next().ok_or_else(malformed)?;
        let mut rest: Vec<NodeId> = lists.collect();

        let symbols = match rest.first() {
            Some(&n) if self.first_token_kind(n) == Some(IrTokenKind::LBracket) => {
                rest.remove(0);
                Some(n)
            }
            _ => None,
        };

        let mut scope = Scope {
            names: HashMap::default(),
            dims: 0,
            symbols: 0,
        };
        for n in self.nodes(dims) {
            let id = self.store.dim(scope.dims);
            self.declare(&mut scope, n, id)?;
            scope.dims += 1;
        }
        if let Some(list) = symbols {
            for n in self.nodes(list) {
                let id = self.store.symbol(scope.symbols);
                self.declare(&mut scope, n, id)?;
                scope.symbols += 1;
            }
        }
        Ok((scope, rest))
    }

    fn first_token_kind(&self, id: NodeId) -> Option<IrTokenKind> {
        let t = self.cst.node(id).token.start_index();
        t.is_valid().then(|| self.buf.get_kind(t))
    }

    fn declare(&self, scope: &mut Scope, name: NodeId, id: AffineExprId) -> Result<()> {
        if self.kind(name) != NodeKind::Name {
            return Err(self.err(ElabErrorKind::Malformed, name));
        }
        let text = self.name_text(name);
        if scope.names.insert(text.clone(), id).is_some() {
            return Err(self.err(ElabErrorKind::DuplicateName(text), name));
        }
        Ok(())
    }

    fn name_text(&self, name: NodeId) -> String {
        self.tokens(name)
            .into_iter()
            .map(|t| self.text(t))
            .collect::<Vec<_>>()
            .join("")
    }

    fn map(&self, body: NodeId) -> Result<AffineMapId> {
        let (scope, rest) = self.signature(body)?;
        let [results] = rest[..] else {
            return Err(self.err(ElabErrorKind::Malformed, body));
        };
        let results = self
            .nodes(results)
            .into_iter()
            .map(|n| self.expr(&scope, n))
            .collect::<Result<Vec<_>>>()?;
        self.store
            .make_map(scope.dims, scope.symbols, results)
            .map_err(|e| self.err(ElabErrorKind::Affine(e), body))
    }

    fn set(&self, body: NodeId) -> Result<AffineSetId> {
        let (scope, rest) = self.signature(body)?;
        let [constraints] = rest[..] else {
            return Err(self.err(ElabErrorKind::Malformed, body));
        };
        let mut out = Vec::new();
        for n in self.nodes(constraints) {
            out.push(self.constraint(&scope, n)?);
        }
        self.store
            .make_set(scope.dims, scope.symbols, out)
            .map_err(|e| self.err(ElabErrorKind::Affine(e), body))
    }

    /// `l >= r` is `l - r >= 0`, `l <= r` is `r - l >= 0`, `l == r` is `l - r == 0`.
    fn constraint(&self, scope: &Scope, node: NodeId) -> Result<(AffineExprId, bool)> {
        if self.kind(node) != NodeKind::InfixOp {
            return Err(self.err(ElabErrorKind::Malformed, node));
        }
        let [lhs, rhs] = self.nodes(node)[..] else {
            return Err(self.err(ElabErrorKind::Malformed, node));
        };
        let (l, r) = (self.expr(scope, lhs)?, self.expr(scope, rhs)?);
        let op: Vec<String> = self
            .tokens(node)
            .into_iter()
            .map(|t| self.text(t))
            .collect();

        let (diff, is_eq) = match op.iter().map(String::as_str).collect::<Vec<_>>()[..] {
            [">="] => (self.store.sub(l, r), false),
            ["<="] => (self.store.sub(r, l), false),
            ["=", "="] => (self.store.sub(l, r), true),
            _ => return Err(self.err(ElabErrorKind::Malformed, node)),
        };
        let diff = diff.map_err(|e| self.err(ElabErrorKind::Affine(e), node))?;
        Ok((diff, is_eq))
    }

    fn expr(&self, scope: &Scope, node: NodeId) -> Result<AffineExprId> {
        let at = |e| self.err(ElabErrorKind::Affine(e), node);
        match self.kind(node) {
            NodeKind::Literal => {
                let text = self
                    .tokens(node)
                    .first()
                    .map(|&t| self.text(t))
                    .unwrap_or_default();
                text.parse::<i64>()
                    .map(|v| self.store.constant(v))
                    .map_err(|_| self.err(ElabErrorKind::BadNumber(text), node))
            }
            NodeKind::Name => {
                let name = self.name_text(node);
                scope
                    .names
                    .get(&name)
                    .copied()
                    .ok_or_else(|| self.err(ElabErrorKind::UnknownName(name), node))
            }
            NodeKind::Paren => match self.nodes(node)[..] {
                [inner] => self.expr(scope, inner),
                _ => Err(self.err(ElabErrorKind::Malformed, node)),
            },
            NodeKind::PrefixOp => match self.nodes(node)[..] {
                [operand] => self.store.neg(self.expr(scope, operand)?).map_err(at),
                _ => Err(self.err(ElabErrorKind::Malformed, node)),
            },
            NodeKind::InfixOp => {
                let [lhs, rhs] = self.nodes(node)[..] else {
                    return Err(self.err(ElabErrorKind::Malformed, node));
                };
                let op = self
                    .tokens(node)
                    .first()
                    .map(|&t| self.text(t))
                    .unwrap_or_default();
                let (l, r) = (self.expr(scope, lhs)?, self.expr(scope, rhs)?);
                match op.as_str() {
                    "+" => self.store.add(l, r),
                    "-" => self.store.sub(l, r),
                    "*" => self.store.mul(l, r),
                    "floordiv" => self.store.floordiv(l, r),
                    "ceildiv" => self.store.ceildiv(l, r),
                    "mod" => self.store.rem(l, r),
                    _ => return Err(self.err(ElabErrorKind::Malformed, node)),
                }
                .map_err(at)
            }
            _ => Err(self.err(ElabErrorKind::Malformed, node)),
        }
    }
}
