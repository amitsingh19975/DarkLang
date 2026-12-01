//! The concrete syntax tree every parser here builds: nodes of a parser's own kind, whose children are tokens and nodes,
//! packed four bytes each in one side array. It is lossless: every token is a child of exactly one node, so a printer
//! or a language server walks the tree and meets the source in order.
//!
//! The IR's parser builds it from an event log, root first ([`Cst`] with its own `OpInfo` table as the extra data); the
//! front end builds it in post-order with [`CstBuilder`], children before their parent, so a subtree is a contiguous
//! range of node ids ending at its root.

use std::num::NonZeroU32;

use dark_lang_diagnostics::span::Span;

use crate::define_index;
use crate::index::Index;
use crate::lexer::token_buffer::TokenIndex;

define_index!(
    /// A node of a concrete syntax tree.
    NodeId {}
);

/// A child of a node: a token, or another node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CstChild {
    Token(TokenIndex),
    Node(NodeId),
}

/// A [`CstChild`] in four bytes, as the tree stores it: a tree has about as many child entries as
/// tokens and nodes together, so they are half of what the tree weighs. The top bit says token.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackedChild(u32);

impl PackedChild {
    const TOKEN: u32 = 1 << 31;

    #[inline(always)]
    pub fn new(child: CstChild) -> Self {
        match child {
            CstChild::Token(t) => PackedChild(t.value() as u32 | Self::TOKEN),
            CstChild::Node(n) => PackedChild(n.value() as u32),
        }
    }

    #[inline(always)]
    pub fn node(n: NodeId) -> Self {
        Self::new(CstChild::Node(n))
    }

    #[inline(always)]
    pub fn token(t: TokenIndex) -> Self {
        Self::new(CstChild::Token(t))
    }

    #[inline(always)]
    pub fn unpack(self) -> CstChild {
        if self.0 & Self::TOKEN != 0 {
            CstChild::Token(TokenIndex::new((self.0 & !Self::TOKEN) as i32))
        } else {
            CstChild::Node(NodeId::new(self.0 as i32))
        }
    }

    /// The same child with every node id moved by `by` (a spliced chunk's nodes); tokens stay.
    #[inline(always)]
    pub fn shifted(self, by: i32) -> Self {
        if self.0 & Self::TOKEN != 0 {
            self
        } else {
            PackedChild((self.0 as i32 + by) as u32)
        }
    }
}

impl std::fmt::Debug for PackedChild {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.unpack().fmt(f)
    }
}

/// The children of a node, read out of the packed array: iterated, indexed and measured like a
/// slice of [`CstChild`], by value.
#[derive(Clone, Copy)]
pub struct Children<'a>(&'a [PackedChild]);

impl<'a> Children<'a> {
    #[inline(always)]
    pub fn new(children: &'a [PackedChild]) -> Self {
        Children(children)
    }

    #[inline(always)]
    pub fn iter(
        self,
    ) -> impl DoubleEndedIterator<Item = CstChild> + ExactSizeIterator + Clone + 'a {
        self.0.iter().map(|c| c.unpack())
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline(always)]
    pub fn first(&self) -> Option<CstChild> {
        self.0.first().map(|c| c.unpack())
    }

    #[inline(always)]
    pub fn last(&self) -> Option<CstChild> {
        self.0.last().map(|c| c.unpack())
    }

    #[inline(always)]
    pub fn get(&self, i: usize) -> Option<CstChild> {
        self.0.get(i).map(|c| c.unpack())
    }

    pub fn to_vec(&self) -> Vec<CstChild> {
        self.iter().collect()
    }

    /// [`iter`](Self::iter) on several threads.
    pub fn par_iter(&self) -> impl rayon::iter::ParallelIterator<Item = CstChild> + 'a {
        use rayon::prelude::*;
        self.0.par_iter().map(|c| c.unpack())
    }
}

impl<'a> IntoIterator for Children<'a> {
    type Item = CstChild;
    type IntoIter = std::iter::Map<std::slice::Iter<'a, PackedChild>, fn(&PackedChild) -> CstChild>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter().map(|c| c.unpack())
    }
}

/// The tokens a node covers: its first, and how many follow it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenSpan(TokenIndex, u32);

impl TokenSpan {
    pub const INVALID: TokenSpan = TokenSpan::new(TokenIndex::INVALID, 0);

    pub const fn new(t: TokenIndex, len: usize) -> Self {
        Self(t, len as u32)
    }

    #[inline]
    pub fn from_toks(s: TokenIndex, e: TokenIndex) -> Self {
        let e = if e.is_valid() { e } else { s };
        let len = (e.value() - s.value()).max(0) as u32;
        Self(s, len)
    }

    #[inline]
    pub fn start_index(&self) -> TokenIndex {
        self.0
    }

    #[inline]
    pub fn end_index(&self) -> TokenIndex {
        TokenIndex::new(self.start_index().value() + self.len() as i32)
    }

    pub fn len(&self) -> usize {
        self.1 as usize
    }

    pub fn is_empty(&self) -> bool {
        self.1 == 0 || !self.is_valid()
    }

    pub fn is_valid(&self) -> bool {
        self.0.is_valid()
    }

    pub fn set_start_token(&mut self, s: TokenIndex) {
        self.0 = s;
    }

    pub fn set_end_token(&mut self, e: TokenIndex) {
        if !e.is_valid() {
            self.1 = 0;
            return;
        }

        let len = (e.value() - self.0.value()).max(0) as u32;
        self.1 = len;
    }
}

impl Default for TokenSpan {
    fn default() -> Self {
        Self::INVALID
    }
}

#[derive(Debug, Clone)]
pub struct CstNode<K> {
    pub kind: K,
    /// Its children: a range of [`Cst::children`].
    pub children: Span,
    /// The tokens it covers, first to last.
    pub token: TokenSpan,
    /// A parser's own index for the node, kept out of the node when most nodes have none: the IR's parser keeps
    /// `1 + ` the index of the node's `OpInfo` here.
    pub data: Option<NonZeroU32>,
}

/// A syntax tree: nodes of kind `K`, their children, and the parser's extra data `E`.
#[derive(Debug, Clone)]
pub struct Cst<K, E = ()> {
    pub nodes: Vec<CstNode<K>>,
    pub children: Vec<PackedChild>,
    pub root: NodeId,
    pub extra: E,
}

impl<K, E: Default> Default for Cst<K, E> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            children: Vec::new(),
            root: NodeId::INVALID,
            extra: E::default(),
        }
    }
}

impl<K, E> Cst<K, E> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline(always)]
    pub fn node(&self, id: NodeId) -> &CstNode<K> {
        debug_assert!(id.index() < self.nodes.len());
        &self.nodes[id.index()]
    }

    #[inline(always)]
    pub fn node_mut(&mut self, id: NodeId) -> &mut CstNode<K> {
        debug_assert!(id.index() < self.nodes.len());
        &mut self.nodes[id.index()]
    }

    #[inline(always)]
    pub fn children_of(&self, id: NodeId) -> Children<'_> {
        Children(&self.children[self.node(id).children.as_range()])
    }
}

/// Where an open node starts: its first child's place on the builder's stack, and the token it starts at.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    stack: u32,
    first: TokenIndex,
}

impl Mark {
    /// The token the node starts at.
    pub fn first(self) -> TokenIndex {
        self.first
    }
}

/// Builds a [`Cst`] in post-order: tokens and finished nodes go on a stack as they come, and finishing a node moves its
/// part of the stack into the tree's children, where it is contiguous, and leaves the node on the stack for its parent.
/// The last node finished is the root.
pub struct CstBuilder<K> {
    cst: Cst<K>,
    stack: Vec<PackedChild>,
}

impl<K> Default for CstBuilder<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K> CstBuilder<K> {
    pub fn new() -> Self {
        Self::with_capacity(0, 0)
    }

    /// Pre-reserves node and child storage for a token buffer of known size, avoiding repeated reallocations.
    pub fn with_capacity(nodes: usize, children: usize) -> Self {
        Self {
            cst: Cst {
                nodes: Vec::with_capacity(nodes),
                children: Vec::with_capacity(children),
                root: NodeId::INVALID,
                extra: (),
            },
            stack: Vec::with_capacity(64),
        }
    }

    /// Opens a node whose first token (if it has any) is `first`.
    #[inline(always)]
    pub fn start(&self, first: TokenIndex) -> Mark {
        Mark {
            stack: self.stack.len() as u32,
            first,
        }
    }

    /// A token, as a child of the innermost open node.
    #[inline(always)]
    pub fn token(&mut self, t: TokenIndex) {
        self.stack.push(PackedChild::token(t));
    }

    /// Finishes the node opened at `mark`, over everything added since, ending at the token `last`.
    #[inline]
    pub fn finish(&mut self, mark: Mark, kind: K, last: TokenIndex) -> NodeId {
        let from = mark.stack as usize;
        let start = self.cst.children.len();
        self.cst.children.extend_from_slice(&self.stack[from..]);
        self.stack.truncate(from);
        let id = NodeId::new(self.cst.nodes.len() as i32);
        let token = if self.cst.children.len() == start {
            // no child: an absent part, at the token it would have started
            TokenSpan::new(mark.first, 0)
        } else {
            TokenSpan::from_toks(mark.first, last)
        };
        self.cst.nodes.push(CstNode {
            kind,
            children: Span::new(start, self.cst.children.len()),
            token,
            data: None,
        });
        self.stack.push(PackedChild::node(id));
        id
    }

    /// Sets a finished node's parser data (`CstNode::data`).
    #[inline(always)]
    pub fn set_data(&mut self, id: NodeId, data: NonZeroU32) {
        self.cst.nodes[id.index()].data = Some(data);
    }

    /// The node most recently finished.
    #[inline(always)]
    pub fn last_node(&self) -> NodeId {
        NodeId::new(self.cst.nodes.len() as i32 - 1)
    }

    pub fn cst(&self) -> &Cst<K> {
        &self.cst
    }

    /// The finished tree: its root is the last node finished, which must be the only thing left on the stack.
    pub fn finish_tree(mut self) -> Cst<K> {
        debug_assert_eq!(self.stack.len(), 1, "one root");
        self.cst.root = self.last_node();
        self.cst
    }
}
