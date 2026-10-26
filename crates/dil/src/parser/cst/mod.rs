use std::sync::Arc;

use dark_lang_common::{
    define_index,
    index::Index,
    lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex},
};
use dark_lang_diagnostics::{
    code_registry::DiagnosticCodeRegistry, consumer::Consumer, emitter::Emitter, span::Span,
};

use crate::{
    lexer::lex::TokenizedBuffer,
    parser::{
        cst::{
            node::{NodeKind, OpInfo},
            parser::Parser,
        },
        ir::{
            context::Context,
            dialect::{reg::DialectRegistry, register_builtins},
            loc::TokenSpan,
        },
    },
};

pub mod asm;
pub mod builder;
pub mod diag;
pub mod dialect;
pub mod event;
pub mod expr;
pub mod grammar;
pub mod marker;
pub mod node;
pub mod op;
pub mod parallel;
pub mod parser;
pub mod recovery;

define_index!(NodeId {
    const ROOT = 0;
});

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CstChild {
    Token(TokenIndex),
    Node(NodeId),
}

#[derive(Debug, Clone)]
pub struct CstNode {
    pub kind: NodeKind,
    pub children: Span,
    pub token: TokenSpan,

    /// Set only on nodes completed with `Marker::complete_op`: 1 + the index into `Cst::ops`
    /// (kept out of the node: most nodes are not ops, and `OpInfo` is most of a node's size).
    pub op: Option<std::num::NonZeroU32>,
}

#[derive(Debug, Clone)]
pub struct Cst {
    pub nodes: Vec<CstNode>,
    pub children: Vec<CstChild>,
    /// What the op nodes are, indexed through `CstNode::op`.
    pub ops: Vec<OpInfo>,
    pub root: NodeId,
}

impl Cst {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            children: Vec::new(),
            ops: Vec::new(),
            root: NodeId::ROOT,
        }
    }

    /// What the op node `id` is, if it is one.
    pub fn op_info(&self, id: NodeId) -> Option<OpInfo> {
        self.node(id).op.map(|i| self.ops[i.get() as usize - 1])
    }

    pub fn node(&self, id: NodeId) -> &CstNode {
        debug_assert!(id.index() < self.nodes.len());
        &self.nodes[id.index()]
    }

    pub fn node_mut(&mut self, id: NodeId) -> &mut CstNode {
        debug_assert!(id.index() < self.nodes.len());
        &mut self.nodes[id.index()]
    }

    pub fn children_of(&self, id: NodeId) -> &[CstChild] {
        let n = self.node(id);
        &self.children[n.children.as_range()]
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

        let store = &buf.value_store;

        match &self.op_info(node_id) {
            Some(op) => writeln!(
                f,
                "{}{:?} [Op: {}]",
                indent_str,
                node.kind,
                op.kind.to_string(&store)
            )?,
            None => writeln!(f, "{}{:?}", indent_str, node.kind)?,
        }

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

/// Result of parsing one buffer. The tree is always complete; errors show up as
/// `NodeKind::Error` nodes plus emitted diagnostics.
pub struct CstOutput {
    pub cst: Cst,
    /// Dialects declared by the source itself.
    pub registry: Arc<DialectRegistry>,
    pub has_error: bool,
}

pub fn parse_cst(
    ctx: Arc<Context>,
    buf: &TokenizedBuffer,
    consumer: &Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    alloc: &dark_lang_adt::sync_bump::SyncBump,
) -> CstOutput {
    parse_cst_with(ctx, buf, consumer, codes, alloc, &parallel::ParallelConfig::default())
}

/// [`parse_cst`] with control over when to parse in parallel. The tree is the same either way.
pub fn parse_cst_with(
    ctx: Arc<Context>,
    buf: &TokenizedBuffer,
    consumer: &Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    alloc: &dark_lang_adt::sync_bump::SyncBump,
    cfg: &parallel::ParallelConfig,
) -> CstOutput {
    if let Some(out) = parallel::parse_cst_parallel(ctx.clone(), buf, codes.clone(), cfg) {
        return out;
    }
    let conv = TokenDiagnosticConverter::new(buf);
    let emitter = Emitter::with_registry(consumer, &conv, codes);

    let mut p = Parser::new(ctx, buf, &emitter, alloc);
    register_builtins(Arc::get_mut(&mut p.registry).expect("registry is not shared yet"), &p.ctx);
    grammar::parse(&mut p);

    let has_error = p.had_error();
    let registry = std::mem::take(&mut p.registry);

    CstOutput {
        cst: builder::build(p.finish()),
        registry,
        has_error,
    }
}
