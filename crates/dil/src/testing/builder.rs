//! Event log → tree, independent of the parser.

use crate::parser::cst::CstOps;
use std::num::NonZeroU32;

use super::*;
use crate::parser::{
    cst::{
        CstChild,
        builder::build,
        event::{Event, EventStream},
        node::{NodeKind as K, OpInfo, OpKind},
    },
    ir::loc::TokenSpan,
};
use dark_lang_common::lexer::token_buffer::TokenIndex;

fn start(kind: K) -> Event {
    Event::Start {
        kind,
        forward_parent: None,
        op: None,
    }
}

fn tok(i: i32) -> Event {
    Event::Token(TokenIndex::new(i))
}

fn stream(events: Vec<Event>) -> EventStream {
    EventStream {
        events,
        ops: vec![],
    }
}

#[test]
fn nests_tokens_and_children_in_order() {
    // Module[ tok0, Name[tok1], tok2 ]
    let cst = build(stream(vec![
        start(K::Module),
        tok(0),
        start(K::Name),
        tok(1),
        Event::Finish,
        tok(2),
        Event::Finish,
    ]));

    assert_eq!(cst.nodes.len(), 2);
    assert_eq!(cst.node(cst.root).kind, K::Module);
    let kids = cst.children_of(cst.root).to_vec();
    assert_eq!(kids.len(), 3);
    assert!(matches!(kids[0], CstChild::Token(t) if t == TokenIndex::new(0)));
    assert!(matches!(kids[1], CstChild::Node(n) if cst.node(n).kind == K::Name));
    assert!(matches!(kids[2], CstChild::Token(t) if t == TokenIndex::new(2)));
}

#[test]
fn precede_wraps_an_already_finished_node() {
    // Name[tok0] was finished, then a parent was opened with `precede`:
    // Module[ Name[tok0], tok1 ]
    let cst = build(stream(vec![
        Event::Start {
            kind: K::Name,
            forward_parent: NonZeroU32::new(3),
            op: None,
        },
        tok(0),
        Event::Finish,
        start(K::Module),
        tok(1),
        Event::Finish,
    ]));

    assert_eq!(cst.node(cst.root).kind, K::Module);
    let kids = cst.children_of(cst.root).to_vec();
    assert!(matches!(kids[0], CstChild::Node(n) if cst.node(n).kind == K::Name));
    assert!(matches!(kids[1], CstChild::Token(t) if t == TokenIndex::new(1)));
}

#[test]
fn precede_chain_of_three_terminates_and_nests_outermost_first() {
    // A precede B precede C  =>  C[ B[ A[tok0] ] ]
    let cst = build(stream(vec![
        Event::Start {
            kind: K::Literal,
            forward_parent: NonZeroU32::new(3),
            op: None,
        },
        tok(0),
        Event::Finish,
        Event::Start {
            kind: K::AttrValue,
            forward_parent: NonZeroU32::new(2),
            op: None,
        },
        Event::Finish,
        start(K::Module),
        Event::Finish,
    ]));

    assert_eq!(cst.node(cst.root).kind, K::Module);
    let kids = cst.children_of(cst.root).to_vec();
    let [CstChild::Node(b)] = kids.as_slice() else {
        panic!("module should hold one node")
    };
    assert_eq!(cst.node(*b).kind, K::AttrValue);
    let inner = cst.children_of(*b).to_vec();
    let [CstChild::Node(a)] = inner.as_slice() else {
        panic!("attr value should hold one node")
    };
    assert_eq!(cst.node(*a).kind, K::Literal);
}

#[test]
fn tombstones_are_skipped() {
    let cst = build(stream(vec![
        start(K::Module),
        Event::Tombstone,
        tok(0),
        Event::Tombstone,
        Event::Finish,
    ]));
    assert_eq!(cst.nodes.len(), 1);
    assert_eq!(cst.children_of(cst.root).len(), 1);
}

#[test]
fn node_token_span_covers_first_to_last_token() {
    let cst = build(stream(vec![
        start(K::Module),
        tok(4),
        tok(5),
        tok(9),
        Event::Finish,
    ]));
    let span = cst.node(cst.root).token;
    assert_eq!(span.start_index(), TokenIndex::new(4));
    assert_eq!(span.end_index(), TokenIndex::new(9));
}

#[test]
fn empty_node_has_invalid_span() {
    let cst = build(stream(vec![start(K::Module), Event::Finish]));
    assert!(!cst.node(cst.root).token.is_valid());
}

#[test]
fn op_info_comes_from_the_side_table() {
    let info = OpInfo {
        kind: OpKind::Unknown(dark_lang_common::value_store::StringLiteralId::new(0)),
        name: TokenSpan::default(),
    };
    let cst = build(EventStream {
        events: vec![
            Event::Start {
                kind: K::Op,
                forward_parent: None,
                op: NonZeroU32::new(1),
            },
            Event::Finish,
        ],
        ops: vec![info],
    });
    assert_eq!(cst.op_info(cst.root), Some(info));
}

#[test]
fn parser_markers_roundtrip_through_the_builder() {
    // abandon + precede, driven through the real Parser rather than hand-written events
    let p = parse_ok("#a = [1];");
    assert_eq!(p.count(K::AttrList), 1);
    assert_lossless(&p);
}
