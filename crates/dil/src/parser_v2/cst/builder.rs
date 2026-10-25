use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::span::Span;

use crate::parser::cst::CstNode;

use super::{Cst, CstChild, NodeId, event::Event};

struct Open {
    node: NodeId,
    children: Vec<CstChild>,
    first: Option<TokenIndex>,
    last: Option<TokenIndex>,
}

pub fn build(mut events: Vec<Event>) -> Cst {
    let mut cst = Cst::new();
    let mut stack: Vec<Open> = vec![];

    for i in 0..events.len() {
        match std::mem::replace(&mut events[i], Event::tombstone()) {
            Event::Start {
                kind,
                op_kind,
                op_flags,
                op_name_token,
                op_name_last_token,
                forward_parent,
            } => {
                // 1. gather the forward-parent chain (self first, outermost last),
                //    tombstoning the parents so their own Start iteration no-ops.
                let mut chain = vec![(kind, op_kind, op_flags, op_name_token, op_name_last_token)];
                let mut fp = forward_parent;

                while let Some(rel) = fp {
                    let j = i + rel as usize;

                    match std::mem::replace(&mut events[j], Event::tombstone()) {
                        Event::Start {
                            kind,
                            op_kind,
                            op_flags,
                            op_name_token,
                            op_name_last_token,
                            forward_parent,
                        } => {
                            chain.push((
                                kind,
                                op_kind,
                                op_flags,
                                op_name_token,
                                op_name_last_token,
                            ));
                            fp = forward_parent;
                        }
                        _ => break,
                    }
                }

                // 2. open them outermost-first so the wrapper encloses the wrapped.
                for (kind, op_kind, op_flags, op_name_token, op_name_last_token) in
                    chain.into_iter().rev()
                {
                    let id = NodeId::new(cst.nodes.len() as i32);
                    cst.nodes.push(CstNode {
                        kind,
                        children_span: Span::new(0, 0),
                        first_token: TokenIndex::new(0),
                        last_token: TokenIndex::new(0),
                        op_kind,
                        op_flags,
                        op_name_token,
                        op_name_last_token,
                    });
                    stack.push(Open {
                        node: id,
                        children: vec![],
                        first: None,
                        last: None,
                    });
                }
            }
            Event::Token(t) => {
                if let Some(top) = stack.last_mut() {
                    top.children.push(CstChild::Token(t));
                    top.first.get_or_insert(t);
                    top.last = Some(t);
                }
            }
            Event::Finish => {
                let done = stack.pop().expect("Finish without start");
                let start = cst.children.len();
                cst.children.extend_from_slice(&done.children);
                let span = Span::new(start, cst.children.len());

                {
                    let node = cst.node_mut(done.node);
                    node.children_span = span;
                    if let Some(f) = done.first {
                        node.first_token = f;
                    }

                    if let Some(l) = done.last {
                        node.last_token = l;
                    }
                }

                match stack.last_mut() {
                    Some(parent) => {
                        parent.children.push(CstChild::Node(done.node));
                        if let Some(f) = done.first {
                            parent.first.get_or_insert(f);
                        }

                        if let Some(l) = done.last {
                            parent.last = Some(l);
                        }
                    }
                    None => {
                        cst.root = done.node;
                    }
                }
            }
            Event::Tombstone => {}
        }
    }

    debug_assert!(stack.is_empty(), "unbalanced Start/Finish");
    cst
}
