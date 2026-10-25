use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::span::Span;

use crate::parser::cst::{
    Cst, CstChild, CstNode, NodeId,
    event::{Event, EventStream},
    node::{NodeKind, OpInfo},
};
use crate::parser::ir::loc::TokenSpan;

struct Open {
    node: NodeId,
    /// Start of this node's children in the shared scratch stack.
    scratch_start: usize,
    first: TokenIndex,
    last: TokenIndex,
}

/// Turn the parser's event log into a [`Cst`].
///
/// Never panics on a log produced by `Parser`: tombstones are skipped, `precede` chains are
/// followed to their end, and a malformed (unbalanced) log is closed off at the end.
pub fn build(stream: EventStream) -> Cst {
    let EventStream { mut events, ops } = stream;
    let op_of = |id: Option<std::num::NonZeroU32>| id.map(|i| ops[i.get() as usize - 1]);
    let mut cst = Cst::new();
    cst.nodes.reserve(events.len() / 3);

    let mut stack: Vec<Open> = Vec::new();
    // One scratch buffer for every open node's children instead of a `Vec` per node.
    let mut scratch: Vec<CstChild> = Vec::new();

    let mut chain: Vec<(NodeKind, Option<OpInfo>)> = Vec::new();

    for i in 0..events.len() {
        match std::mem::replace(&mut events[i], Event::Tombstone) {
            Event::Tombstone => {}

            Event::Start {
                kind,
                forward_parent,
                op,
            } => {
                // `precede` links a node to its (later-started) parent, possibly several deep.
                chain.clear();
                chain.push((kind, op_of(op)));

                let mut at = i;
                let mut next = forward_parent;
                while let Some(rel) = next {
                    at += rel.get() as usize;
                    match std::mem::replace(&mut events[at], Event::Tombstone) {
                        Event::Start {
                            kind,
                            forward_parent,
                            op,
                        } => {
                            chain.push((kind, op_of(op)));
                            next = forward_parent;
                        }
                        _ => break,
                    }
                }

                // outermost first
                for (kind, op) in chain.drain(..).rev() {
                    let id = NodeId::new(cst.nodes.len() as i32);
                    cst.nodes.push(CstNode {
                        kind,
                        children: Span::default(),
                        token: TokenSpan::default(),
                        op,
                    });
                    stack.push(Open {
                        node: id,
                        scratch_start: scratch.len(),
                        first: TokenIndex::INVALID,
                        last: TokenIndex::INVALID,
                    });
                }
            }

            Event::Token(t) => {
                if let Some(top) = stack.last_mut() {
                    scratch.push(CstChild::Token(t));
                    if !top.first.is_valid() {
                        top.first = t;
                    }
                    top.last = t;
                }
            }

            Event::Finish => close(&mut cst, &mut stack, &mut scratch),
        }
    }

    debug_assert!(stack.is_empty(), "unbalanced Start/Finish");
    while !stack.is_empty() {
        close(&mut cst, &mut stack, &mut scratch);
    }

    cst
}

fn close(cst: &mut Cst, stack: &mut Vec<Open>, scratch: &mut Vec<CstChild>) {
    let Some(done) = stack.pop() else { return };

    let start = cst.children.len();
    cst.children.extend(scratch.drain(done.scratch_start..));

    let end = cst.children.len();
    let node = cst.node_mut(done.node);
    node.children = Span::new(start, end);
    node.token.set_start_token(done.first);
    node.token.set_end_token(done.last);

    match stack.last_mut() {
        Some(parent) => {
            // the child's entry must live in the parent's region of the scratch stack
            scratch.push(CstChild::Node(done.node));
            if !parent.first.is_valid() {
                parent.first = done.first;
            }
            if done.last.is_valid() {
                parent.last = done.last;
            }
        }
        None => cst.root = done.node,
    }
}
