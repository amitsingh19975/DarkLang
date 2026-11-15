//! Test harness and suites for the new parser (lex → CST).
//!
//! ```ignore
//! let p = parse("#a = [1, 2];");
//! assert!(p.is_clean());
//! assert_eq!(p.shape(), "(Module (AttrAlias # (Name a) = ...))");
//! ```
//!
//! Suites: `grammar` (what valid input parses to), `recovery` (invalid input terminates and
//! yields a complete tree), `builder` (event log → tree).

use std::sync::Arc;

use dark_lang_common::{
    index::Index, lexer::source_manager::SourceManager, value_store::SharedValueStores,
};
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use crate::{
    lexer::{lex::TokenizedBuffer, lex::lex, tokens::IrTokenKind},
    parser::{
        cst::{Cst, CstChild, NodeId, node::NodeKind, parse_cst},
        ir::context::Context,
    },
};

#[cfg(test)]
mod affine;
#[cfg(test)]
pub(crate) mod affine_interp;
#[cfg(test)]
mod asm;
#[cfg(test)]
mod builder;
#[cfg(test)]
mod builder_api;
#[cfg(test)]
pub(crate) mod convert;
#[cfg(test)]
mod declarative;
#[cfg(test)]
mod dialect;
#[cfg(test)]
mod examples;
#[cfg(test)]
mod expr;
#[cfg(test)]
mod generics;
#[cfg(test)]
mod grammar;
#[cfg(test)]
mod ir;
#[cfg(test)]
mod lexer;
#[cfg(test)]
mod ops;
#[cfg(test)]
pub(crate) mod oracle;
#[cfg(test)]
mod ownership_fuzz;
#[cfg(test)]
mod parallel;
#[cfg(test)]
mod recovery;

/// One parsed source string: the tree, its tokens, and everything the parser reported.
pub struct Parsed {
    pub cst: Cst,
    pub buf: TokenizedBuffer,
    /// Rendered diagnostics from lexer and parser.
    pub diagnostics: String,
    /// Parser-reported error (lexer-only errors, such as E038, show up in `diagnostics`).
    pub has_error: bool,
}

pub fn parse(src: &str) -> Parsed {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let store = Arc::new(SharedValueStores::new());
    let source = Arc::new(SourceManager::from_string("<test>", src.to_owned()));
    let codes = dark_lang_diagnostics::code_registry();

    let buf = lex(store, source, consumer.clone(), codes.clone());
    let ctx = Arc::new(Context::new());
    #[cfg(test)]
    ctx.register_dialect(Arc::new(dialect::TestDialect));
    let bump = dark_lang_adt::sync_bump::SyncBump::new();
    let out = parse_cst(ctx, &buf, &consumer, codes, &bump);

    Parsed {
        cst: out.cst,
        buf,
        diagnostics: capture.take(),
        has_error: out.has_error,
    }
}

impl Parsed {
    pub fn is_clean(&self) -> bool {
        !self.has_error && self.diagnostics.is_empty()
    }

    /// Number of diagnostics (each starts with `error`).
    pub fn error_count(&self) -> usize {
        self.diagnostics.matches("error[").count()
    }

    pub fn root(&self) -> NodeId {
        self.cst.root
    }

    /// All nodes of `kind`, in creation (pre-)order.
    pub fn nodes(&self, kind: NodeKind) -> Vec<NodeId> {
        (0..self.cst.nodes.len())
            .map(|i| NodeId::new(i as i32))
            .filter(|&id| self.cst.node(id).kind == kind)
            .collect()
    }

    pub fn count(&self, kind: NodeKind) -> usize {
        self.nodes(kind).len()
    }

    /// Source text of a node's tokens, space-separated.
    pub fn text(&self, id: NodeId) -> String {
        let mut out = Vec::new();
        self.collect_text(id, &mut out);
        out.join(" ")
    }

    fn collect_text(&self, id: NodeId, out: &mut Vec<String>) {
        for c in self.cst.children_of(id) {
            match c {
                CstChild::Token(t) => out.push(self.buf.get_token_text(t).into_owned()),
                CstChild::Node(n) => self.collect_text(n, out),
            }
        }
    }

    /// Kinds of the direct child nodes (tokens skipped).
    pub fn child_kinds(&self, id: NodeId) -> Vec<NodeKind> {
        self.cst
            .children_of(id)
            .iter()
            .filter_map(|c| match c {
                CstChild::Node(n) => Some(self.cst.node(n).kind),
                CstChild::Token(_) => None,
            })
            .collect()
    }

    /// Compact s-expression of the whole tree: `(Kind child ...)`, tokens as their text,
    /// file start/end markers omitted.
    pub fn shape(&self) -> String {
        self.shape_of(self.root())
    }

    /// [`shape`](Self::shape) of one subtree.
    pub fn shape_of(&self, id: NodeId) -> String {
        let mut s = String::new();
        self.shape_node(id, &mut s);
        s
    }

    fn shape_node(&self, id: NodeId, out: &mut String) {
        out.push('(');
        out.push_str(&format!("{:?}", self.cst.node(id).kind));
        for c in self.cst.children_of(id) {
            match c {
                CstChild::Token(t) => {
                    if matches!(
                        self.buf.get_kind(t),
                        IrTokenKind::FileStart | IrTokenKind::FileEnd
                    ) {
                        continue;
                    }
                    out.push(' ');
                    out.push_str(&self.buf.get_token_text(t));
                }
                CstChild::Node(n) => {
                    out.push(' ');
                    self.shape_node(n, out);
                }
            }
        }
        out.push(')');
    }
}

/// Parse `src`, assert it is error-free, and return the parse.
#[track_caller]
pub fn parse_ok(src: &str) -> Parsed {
    let p = parse(src);
    assert!(
        p.is_clean(),
        "unexpected diagnostics for {src:?}:\n{}",
        p.diagnostics
    );
    p
}

/// Assert `src` parses cleanly to exactly `shape`.
#[track_caller]
pub fn assert_shape(src: &str, shape: &str) {
    let p = parse_ok(src);
    assert_eq!(p.shape(), shape, "shape mismatch for {src:?}");
}

/// Every token appears in the tree exactly once, in source order.
#[track_caller]
pub fn assert_lossless(p: &Parsed) {
    fn walk(cst: &Cst, id: NodeId, out: &mut Vec<i32>) {
        for c in cst.children_of(id) {
            match c {
                CstChild::Token(t) => out.push(t.value()),
                CstChild::Node(n) => walk(cst, n, out),
            }
        }
    }
    let mut toks = Vec::new();
    walk(&p.cst, p.root(), &mut toks);
    let expected: Vec<i32> = (0..p.buf.size() as i32).collect();
    assert_eq!(toks, expected, "tokens lost, duplicated or reordered");
}
