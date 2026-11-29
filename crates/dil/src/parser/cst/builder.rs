use std::mem::MaybeUninit;

use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::span::Span;
use rayon::prelude::*;

use crate::parser::cst::{
    Cst, CstNode, NodeId, PackedChild,
    event::{Event, EventStream},
    node::{NodeKind, OpInfo},
};
use crate::parser::ir::loc::TokenSpan;

struct Open {
    node: NodeId,
    /// Where the node is in the builder's own list of nodes (spliced chunks are not in it).
    index: usize,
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

/// A chunk spliced in: where its nodes and child entries go in the finished tree.
struct Spliced {
    chunk: usize,
    /// How many of the builder's own nodes and child entries came before it.
    own_nodes: usize,
    own_children: usize,
    /// Chunk node `n` (n >= 1) becomes id `n + node_off`; its nodes' child positions and its
    /// child entries land at `child_off` and after.
    node_off: usize,
    child_off: usize,
    /// Added to the op indices of the chunk's nodes (its ops follow the builder's own).
    op_off: u32,
}

/// The builder's state: the nodes and child entries it makes itself, and where the spliced
/// chunks fall among them. Ids and positions are those of the finished tree, in which a chunk's
/// nodes sit where the splice was, so they are counted here but not stored.
struct Builder {
    own_nodes: Vec<CstNode>,
    own_children: Vec<PackedChild>,
    /// Ids handed out so far (own nodes and the chunks' nodes).
    next_id: usize,
    /// Child entries so far (own, and the chunks').
    child_len: usize,
    spliced: Vec<Spliced>,
    root: NodeId,
}

/// [`build`], with the trees of the chunks the parser left `Splice` events for. Each chunk is a
/// tree whose root stands for the node open where it is spliced in: the root's children become
/// that node's, and the rest goes in as it is, so the result is the tree a parse of the whole
/// file would have built.
///
/// Chunks are not copied one after the other: the builder only counts where they go, and the
/// finished arrays are then filled in parallel, each chunk shifting its own ids as it is written.
pub fn build_with(stream: EventStream, chunks: Vec<Cst>) -> Cst {
    let EventStream { mut events, ops } = stream;
    let mut b = Builder {
        own_nodes: Vec::with_capacity(events.len() / 3),
        own_children: Vec::with_capacity(events.len()),
        next_id: 0,
        child_len: 0,
        spliced: Vec::new(),
        root: super::ROOT,
    };

    let mut stack: Vec<Open> = Vec::new();
    // One scratch buffer for every open node's children instead of a `Vec` per node.
    let mut scratch: Vec<PackedChild> = Vec::new();

    let mut chain: Vec<(NodeKind, Option<std::num::NonZeroU32>)> = Vec::new();
    let mut op_total = ops.len() as u32;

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
                chain.push((kind, op));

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
                            chain.push((kind, op));
                            next = forward_parent;
                        }
                        _ => break,
                    }
                }

                // outermost first
                for (kind, op) in chain.drain(..).rev() {
                    let id = NodeId::new(b.next_id as i32);
                    b.next_id += 1;
                    b.own_nodes.push(CstNode {
                        kind,
                        children: Span::default(),
                        token: TokenSpan::default(),
                        data: op,
                    });
                    stack.push(Open {
                        node: id,
                        index: b.own_nodes.len() - 1,
                        scratch_start: scratch.len(),
                        first: TokenIndex::INVALID,
                        last: TokenIndex::INVALID,
                    });
                }
            }

            Event::Token(t) => {
                if let Some(top) = stack.last_mut() {
                    scratch.push(PackedChild::token(t));
                    if !top.first.is_valid() {
                        top.first = t;
                    }
                    top.last = t;
                }
            }

            Event::Finish => close(&mut b, &mut stack, &mut scratch),

            Event::Splice(at) => {
                let Some(chunk) = chunks.get(at as usize) else {
                    continue;
                };
                let root = chunk.node(chunk.root);
                let root_children = root.children.as_range();
                // chunk node `n` (n >= 1) becomes `n + node_off`
                let node_off = b.next_id - 1;
                let child_off = b.child_len;
                for child in &chunk.children[root_children.clone()] {
                    scratch.push(child.shifted(node_off as i32));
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
                b.spliced.push(Spliced {
                    chunk: at as usize,
                    own_nodes: b.own_nodes.len(),
                    own_children: b.own_children.len(),
                    node_off,
                    child_off,
                    op_off: op_total,
                });
                op_total += chunk.extra.len() as u32;
                b.next_id += chunk.nodes.len() - 1;
                b.child_len += root_children.start;
            }
        }
    }

    debug_assert!(stack.is_empty(), "unbalanced Start/Finish");
    while !stack.is_empty() {
        close(&mut b, &mut stack, &mut scratch);
    }

    assemble(b, chunks, ops)
}

/// The counting `close` of the builder: the child entries a node gets are at the builder's
/// running position, which includes the chunks spliced in before.
fn close(b: &mut Builder, stack: &mut Vec<Open>, scratch: &mut Vec<PackedChild>) {
    let Some(done) = stack.pop() else { return };

    let start = b.child_len;
    let before = b.own_children.len();
    b.own_children.extend(scratch.drain(done.scratch_start..));
    b.child_len += b.own_children.len() - before;
    let node = &mut b.own_nodes[done.index];
    node.children = Span::new(start, b.child_len);
    node.token.set_start_token(done.first);
    node.token.set_end_token(done.last);

    match stack.last_mut() {
        Some(parent) => {
            // the child's entry must live in the parent's region of the scratch stack
            scratch.push(PackedChild::node(done.node));
            if !parent.first.is_valid() {
                parent.first = done.first;
            }
            if done.last.is_valid() {
                parent.last = done.last;
            }
        }
        None => b.root = done.node,
    }
}

/// One stretch of an output array, and what fills it.
enum Piece<'a, T> {
    /// The builder's own entries.
    Own(&'a [T]),
    /// A chunk's entries, shifted by the splice. They are freed once copied.
    Chunk(Vec<T>, &'a Spliced),
}

/// Splits `room` into the stretches of `lens`, in order.
fn stretches<'a, T>(
    mut room: &'a mut [MaybeUninit<T>],
    lens: impl Iterator<Item = usize>,
) -> Vec<&'a mut [MaybeUninit<T>]> {
    lens.map(|len| {
        let (mine, rest) = std::mem::take(&mut room).split_at_mut(len);
        room = rest;
        mine
    })
    .collect()
}

/// Fills the finished arrays: the builder's own nodes and child entries, with each chunk's put
/// where it was spliced in, shifted as it is written.
fn assemble(b: Builder, chunks: Vec<Cst>, mut ops: Vec<OpInfo>) -> Cst {
    if b.spliced.is_empty() {
        return Cst {
            nodes: b.own_nodes,
            children: b.own_children,
            extra: ops,
            root: b.root,
        };
    }

    let mut chunks: Vec<Option<Cst>> = chunks.into_iter().map(Some).collect();
    let Builder {
        own_nodes,
        own_children,
        next_id,
        child_len,
        spliced,
        root,
    } = b;

    let mut nodes: Vec<CstNode> = Vec::with_capacity(next_id);
    let mut children: Vec<PackedChild> = Vec::with_capacity(child_len);

    // the stretches in order: own run, chunk, own run, chunk, …, own run
    let (mut node_pieces, mut child_pieces) = (Vec::new(), Vec::new());
    let (mut node_lens, mut child_lens) = (Vec::new(), Vec::new());
    let (mut n_at, mut c_at) = (0, 0);
    for s in &spliced {
        let chunk = chunks[s.chunk].take().expect("a chunk is spliced once");
        let root_children = chunk.node(chunk.root).children.as_range().start;
        ops.extend_from_slice(&chunk.extra);
        // the chunk's root (its first node) stands for the node it is spliced into
        let Cst {
            nodes,
            mut children,
            ..
        } = chunk;
        children.truncate(root_children);
        node_pieces.push(Piece::Own(&own_nodes[n_at..s.own_nodes]));
        node_lens.push(s.own_nodes - n_at);
        node_lens.push(nodes.len() - 1);
        node_pieces.push(Piece::Chunk(nodes, s));
        child_pieces.push(Piece::Own(&own_children[c_at..s.own_children]));
        child_lens.push(s.own_children - c_at);
        child_lens.push(children.len());
        child_pieces.push(Piece::Chunk(children, s));
        (n_at, c_at) = (s.own_nodes, s.own_children);
    }
    node_pieces.push(Piece::Own(&own_nodes[n_at..]));
    node_lens.push(own_nodes.len() - n_at);
    child_pieces.push(Piece::Own(&own_children[c_at..]));
    child_lens.push(own_children.len() - c_at);

    let node_room = stretches(nodes.spare_capacity_mut(), node_lens.into_iter());
    let child_room = stretches(children.spare_capacity_mut(), child_lens.into_iter());

    let fill_nodes = |(room, piece): (&mut [MaybeUninit<CstNode>], Piece<CstNode>)| match piece {
        Piece::Own(src) => {
            for (dst, n) in room.iter_mut().zip(src.iter()) {
                dst.write(n.clone());
            }
        }
        Piece::Chunk(nodes, s) => {
            for (dst, n) in room.iter_mut().zip(nodes.into_iter().skip(1)) {
                let mut n = n;
                let r = n.children.as_range();
                n.children = Span::new(r.start + s.child_off, r.end + s.child_off);
                n.data =
                    n.data.and_then(|o| std::num::NonZeroU32::new(o.get() + s.op_off));
                dst.write(n);
            }
        }
    };
    let fill_children =
        |(room, piece): (&mut [MaybeUninit<PackedChild>], Piece<PackedChild>)| match piece {
            Piece::Own(src) => {
                for (dst, c) in room.iter_mut().zip(src.iter()) {
                    dst.write(*c);
                }
            }
            Piece::Chunk(children, s) => {
                for (dst, c) in room.iter_mut().zip(children) {
                    dst.write(c.shifted(s.node_off as i32));
                }
            }
        };
    // a chunk's nodes and children are filled in by the same task, so each chunk is freed as
    // soon as it is in place and the old and new copies are not both whole at once
    let tasks = node_room
        .into_iter()
        .zip(node_pieces)
        .zip(child_room.into_iter().zip(child_pieces));
    if next_id >= 1 << 16 {
        tasks
            .collect::<Vec<_>>()
            .into_par_iter()
            .for_each(|(nodes, children)| {
                fill_nodes(nodes);
                fill_children(children);
            });
    } else {
        tasks.for_each(|(nodes, children)| {
            fill_nodes(nodes);
            fill_children(children);
        });
    }
    // SAFETY: the stretches tile `0..next_id` and `0..child_len`, and each was written in full.
    unsafe {
        nodes.set_len(next_id);
        children.set_len(child_len);
    }

    Cst {
        nodes,
        children,
        extra: ops,
        root,
    }
}
