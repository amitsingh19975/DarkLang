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
    build_with(stream, Vec::new())
}

/// Where a spliced chunk's nodes and child entries landed, to be shifted into place afterwards.
struct Placed {
    nodes: std::ops::Range<usize>,
    children: std::ops::Range<usize>,
    /// Added to the ids of nodes in the chunk (which count from its own root).
    node_off: usize,
    /// Added to the positions its nodes list their children at.
    child_off: usize,
}

/// [`build`], with the trees of the chunks the parser left `Splice` events for. Each chunk is a
/// tree whose root stands for the node open where it is spliced in: the root's children become
/// that node's, and the rest is appended, so the result is the tree a parse of the whole file
/// would have built.
pub fn build_with(stream: EventStream, mut chunks: Vec<Cst>) -> Cst {
    let EventStream { mut events, ops } = stream;
    let mut placed: Vec<Placed> = Vec::new();
    let op_of = |id: Option<std::num::NonZeroU32>| id.map(|i| ops[i.get() as usize - 1]);
    let mut cst = Cst::new();
    // room for the spliced chunks as well, or the arrays are copied again as they grow
    cst.nodes.reserve(events.len() / 3 + chunks.iter().map(|c| c.nodes.len()).sum::<usize>());
    cst.children.reserve(chunks.iter().map(|c| c.children.len()).sum::<usize>());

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

            Event::Splice(at) => {
                let Some(chunk) = chunks.get_mut(at as usize) else {
                    continue;
                };
                let root = chunk.node(chunk.root).clone();
                let root_children = root.children.as_range();
                // chunk node `n` (n >= 1) becomes `n + node_off`
                let node_off = cst.nodes.len() - 1;
                let child_off = cst.children.len();
                for child in &chunk.children[root_children.clone()] {
                    scratch.push(match *child {
                        CstChild::Node(n) => CstChild::Node(NodeId::new(n.value() + node_off as i32)),
                        token => token,
                    });
                }
                if let Some(top) = stack.last_mut() {
                    let (first, last) = (root.token.start_index(), root.token.end_index());
                    if first.is_valid() {
                        if !top.first.is_valid() {
                            top.first = first;
                        }
                        top.last = last;
                    }
                }
                let before = (cst.nodes.len(), cst.children.len());
                cst.nodes.extend(chunk.nodes.drain(1..));
                cst.children.extend_from_slice(&chunk.children[..root_children.start]);
                placed.push(Placed {
                    nodes: before.0..cst.nodes.len(),
                    children: before.1..cst.children.len(),
                    node_off,
                    child_off,
                });
            }
        }
    }

    debug_assert!(stack.is_empty(), "unbalanced Start/Finish");
    while !stack.is_empty() {
        close(&mut cst, &mut stack, &mut scratch);
    }

    shift_placed(&mut cst, &placed);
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

/// Moves what the spliced chunks brought into place: their nodes' children positions and the
/// node ids in their child entries are still the chunk's own. Chunks are apart in the arrays, so
/// with many nodes they are done on several threads.
fn shift_placed(cst: &mut Cst, placed: &[Placed]) {
    use rayon::prelude::*;

    let big = cst.nodes.len() >= 1 << 16;

    // disjoint, in order: split the arrays at the chunks
    fn pieces<'a, T>(mut rest: &'a mut [T], ranges: impl Iterator<Item = std::ops::Range<usize>>) -> Vec<&'a mut [T]> {
        let (mut taken, mut out) = (0, Vec::new());
        for r in ranges {
            let (_, tail) = rest.split_at_mut(r.start - taken);
            let (mine, tail) = tail.split_at_mut(r.len());
            out.push(mine);
            rest = tail;
            taken = r.end;
        }
        out
    }
    let nodes = pieces(&mut cst.nodes, placed.iter().map(|p| p.nodes.clone()));
    let children = pieces(&mut cst.children, placed.iter().map(|p| p.children.clone()));
    let shift = |((nodes, children), p): ((&mut [CstNode], &mut [CstChild]), &Placed)| {
        for n in nodes {
            let r = n.children.as_range();
            n.children = Span::new(r.start + p.child_off, r.end + p.child_off);
        }
        for c in children {
            if let CstChild::Node(n) = c {
                *n = NodeId::new(n.value() + p.node_off as i32);
            }
        }
    };
    let work: Vec<_> = nodes.into_iter().zip(children).zip(placed).collect();
    if big {
        work.into_par_iter().for_each(shift);
    } else {
        work.into_iter().for_each(shift);
    }
}
