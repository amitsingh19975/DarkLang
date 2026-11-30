use std::sync::Arc;

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_diagnostics::{
    code_registry::DiagnosticCodeRegistry, consumer::Consumer, emitter::Emitter,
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

pub use dark_lang_common::cst::{Children, CstChild, NodeId, PackedChild};

/// The DIL tree's root: built top-down, the first node is the module.
pub const ROOT: NodeId = NodeId::new(0);

/// The IR's tree: the shared tree with the IR's node kinds, and its ops' `OpInfo` as the extra data (a node's `data`
/// is `1 + ` its index there).
pub type Cst = dark_lang_common::cst::Cst<NodeKind, Vec<OpInfo>>;
pub type CstNode = dark_lang_common::cst::CstNode<NodeKind>;

/// What only the IR's tree has: its ops, and its printer.
pub trait CstOps {
    /// What the op node `id` is, if it is one.
    fn op_info(&self, id: NodeId) -> Option<OpInfo>;

    fn print(&self, f: &mut std::fmt::Formatter<'_>, buf: &TokenizedBuffer) -> std::fmt::Result;

    fn display<'a>(&'a self, buf: &'a TokenizedBuffer) -> CstPrinter<'a>;
}

impl CstOps for Cst {
    fn op_info(&self, id: NodeId) -> Option<OpInfo> {
        self.node(id).data.map(|i| self.extra[i.get() as usize - 1])
    }

    fn print(&self, f: &mut std::fmt::Formatter<'_>, buf: &TokenizedBuffer) -> std::fmt::Result {
        print_node(self, self.root, f, buf, 0)
    }

    fn display<'a>(&'a self, buf: &'a TokenizedBuffer) -> CstPrinter<'a> {
        CstPrinter { cst: self, buf }
    }
}

fn print_node(
        cst: &Cst,
        node_id: NodeId,
        f: &mut std::fmt::Formatter<'_>,
        buf: &TokenizedBuffer,
        indent: usize,
    ) -> std::fmt::Result {
        let node = cst.node(node_id);
        let indent_str = "  ".repeat(indent);

        let store = &buf.value_store;

        match &cst.op_info(node_id) {
            Some(op) => writeln!(
                f,
                "{}{:?} [Op: {}]",
                indent_str,
                node.kind,
                op.kind.to_string(&store)
            )?,
            None => writeln!(f, "{}{:?}", indent_str, node.kind)?,
        }

        for child in cst.children_of(node_id) {
            match child {
                CstChild::Token(token_idx) => {
                    let token_text = buf.get_token_text(token_idx);
                    writeln!(f, "  {}{:?} -> {:?}", indent_str, token_idx, token_text)?;
                }
                CstChild::Node(sub_node_id) => {
                    print_node(cst, sub_node_id, f, buf, indent + 1)?;
                }
            }
        }

        Ok(())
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
    parse_cst_with(
        ctx,
        buf,
        consumer,
        codes,
        alloc,
        &parallel::ParallelConfig::default(),
    )
}

/// One region (`{ ... }`) where it is in `buf`: the IR text of a file of another language (a front end's `fn.ir` body
/// and `#ir` snippet), lexed by the IR's rules into that file's buffer. `open` is the region's `{`; the parse reads up
/// to its `}`, and the tree's tokens are `buf`'s. Its root is a `Module` holding the `Region`; what the other language
/// names (aliases, symbols, its types) is left for conversion to resolve.
pub fn parse_region_cst(
    ctx: Arc<Context>,
    buf: &TokenizedBuffer,
    open: TokenIndex,
    consumer: &Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    alloc: &dark_lang_adt::sync_bump::SyncBump,
) -> CstOutput {
    let conv = TokenDiagnosticConverter::new(buf);
    let emitter = Emitter::with_registry(consumer, &conv, codes);

    let mut p = Parser::new(ctx, buf, &emitter, alloc);
    p.pos = open;
    p.limit = buf.get_matched_closing_token(open).value() + 1;
    register_builtins(
        Arc::get_mut(&mut p.registry).expect("registry is not shared yet"),
        &p.ctx,
    );
    grammar::parse_region_only(&mut p);

    let has_error = p.had_error();
    let registry = std::mem::take(&mut p.registry);

    CstOutput {
        cst: builder::build(p.finish()),
        registry,
        has_error,
    }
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
    register_builtins(
        Arc::get_mut(&mut p.registry).expect("registry is not shared yet"),
        &p.ctx,
    );
    grammar::parse(&mut p);

    let has_error = p.had_error();
    let registry = std::mem::take(&mut p.registry);

    CstOutput {
        cst: builder::build(p.finish()),
        registry,
        has_error,
    }
}
