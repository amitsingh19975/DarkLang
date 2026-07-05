use std::sync::Arc;

use dark_lang_common::{
    define_index,
    index::Index,
    lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex},
};
use dark_lang_diagnostics::{
    code_registry::DiagnosticCodeRegistry, consumer::Consumer, emitter::Emitter, span::Span,
};
use kind::{NodeKind, OpKind};

use crate::lexer::lex::TokenizedBuffer;

use super::{ir::context::Context, op_flags::OpFlags};

pub mod builder;
pub mod converter;
pub mod diag;
pub mod dialect;
pub mod event;
pub mod expr_parser;
pub mod grammar;
pub mod kind;
pub mod marker;
pub mod parser;

define_index!(NodeId {
    const ROOT = 0;
});

#[derive(Clone, Copy, Debug)]
pub enum CstChild {
    Token(TokenIndex),
    Node(NodeId),
}

#[derive(Debug, Clone)]
pub struct CstNode {
    pub kind: NodeKind,
    pub children_span: Span,
    pub first_token: TokenIndex,
    pub last_token: TokenIndex,

    pub op_kind: OpKind,
    pub op_flags: OpFlags,
}

#[derive(Debug, Clone)]
pub struct Cst {
    pub nodes: Vec<CstNode>,
    pub children: Vec<CstChild>,
    pub root: NodeId,
}

impl Cst {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            children: Vec::new(),
            root: NodeId::ROOT,
        }
    }

    pub fn node(&self, id: NodeId) -> &CstNode {
        &self.nodes[id.index()]
    }

    pub fn node_mut(&mut self, id: NodeId) -> &mut CstNode {
        &mut self.nodes[id.index()]
    }

    pub fn children_of(&self, id: NodeId) -> &[CstChild] {
        let n = self.node(id);
        &self.children[n.children_span.as_range()]
    }

    pub fn print(
        &self,
        f: &mut std::fmt::Formatter<'_>,
        buf: &TokenizedBuffer,
    ) -> std::fmt::Result {
        self.print_node(self.root, f, buf, 0)
    }

    fn print_node(
        &self,
        node_id: NodeId,
        f: &mut std::fmt::Formatter<'_>,
        buf: &TokenizedBuffer,
        indent: usize,
    ) -> std::fmt::Result {
        let node = self.node(node_id);
        let indent_str = "  ".repeat(indent);

        let store = buf.value_store.read().unwrap();

        writeln!(
            f,
            "{}{:?} [Op: {}, flags: {}]",
            indent_str,
            node.kind,
            node.op_kind.to_string(&store),
            node.op_flags
        )?;

        for child in self.children_of(node_id) {
            match child {
                CstChild::Token(token_idx) => {
                    let token_text = buf.get_token_text(*token_idx);
                    writeln!(f, "  {}{:?} -> {:?}", indent_str, token_idx, token_text)?;
                }
                CstChild::Node(sub_node_id) => {
                    self.print_node(*sub_node_id, f, buf, indent + 1)?;
                }
            }
        }

        Ok(())
    }
}

pub struct CstPrinter<'a> {
    cst: &'a Cst,
    buf: &'a TokenizedBuffer,
}

impl<'a> std::fmt::Display for CstPrinter<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.cst.print(f, self.buf)
    }
}

impl Cst {
    pub fn display<'a>(&'a self, buf: &'a TokenizedBuffer) -> CstPrinter<'a> {
        CstPrinter { cst: self, buf }
    }
}

/// Lex-tokens → CST. Also hands back the dialect registry the parser built
/// (builtins + any source-declared dialects) so a following conversion pass can
/// resolve the same `DialectId`s.
fn parse_cst_core(
    ctx: Arc<Context>,
    buf: &TokenizedBuffer,
    consumer: &Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    alloc: &bumpalo::Bump,
) -> (Cst, super::dialect_reg::DialectRegistry, bool) {
    let conv = TokenDiagnosticConverter::new(buf);
    let emitter = Emitter::with_registry(consumer, &conv, codes);

    let mut p = parser::Parser::new(ctx, buf, &emitter, alloc);
    crate::parser::dialects::register_builtins(&mut p.registry);
    grammar::parse(&mut p);
    let has_error = p.has_error;
    let registry = std::mem::take(&mut p.registry);
    (builder::build(p.finish()), registry, has_error)
}

/// Parse a source buffer to its CST (no lowering). For grammar-level work and
/// CST dumps; use [`parse_module`] to get the IR.
pub fn parse_cst(
    ctx: Arc<Context>,
    buf: &TokenizedBuffer,
    consumer: &Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    alloc: &bumpalo::Bump,
) -> (Cst, bool) {
    let (cst, _registry, has_error) = parse_cst_core(ctx, buf, consumer, codes, alloc);
    (cst, has_error)
}

/// Parse a source buffer all the way to an IR [`Module`]: tokens → CST → IR. The
/// module takes ownership of `buf`. `has_error` is `true` if either parsing or
/// lowering reported a diagnostic.
pub fn parse_module(
    ctx: Arc<Context>,
    buf: TokenizedBuffer,
    consumer: &Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    alloc: &bumpalo::Bump,
) -> (super::ir::module::Module, bool) {
    // Scope the parse so its emitter (which borrows `buf`) is gone before `buf`
    // moves into the converter.
    let (cst, registry, has_error) =
        parse_cst_core(ctx.clone(), &buf, consumer, codes.clone(), alloc);
    let module = converter::convert(&cst, buf, &ctx, registry, consumer, codes);
    (module, has_error)
}
