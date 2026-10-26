//! Lexer behaviour that does not depend on the parser.

use std::sync::Arc;

use dark_lang_common::{
    index::Index,
    lexer::{source_manager::SourceManager, token_buffer::TokenIndex},
    value_store::SharedValueStores,
};
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use crate::lexer::{lex::{TokenizedBuffer, lex}, tokens::IrTokenKind};

fn lexed(src: &str) -> (TokenizedBuffer, Arc<StringConsumer>) {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let store = Arc::new(SharedValueStores::new());
    let source = Arc::new(SourceManager::from_string("<test>", src.to_owned()));
    let codes = dark_lang_diagnostics::code_registry();
    (lex(store, source, consumer, codes), capture)
}

/// `(kind, text, line)` of every token but the file's start and end.
fn tokens(src: &str) -> Vec<(IrTokenKind, String, i32)> {
    let (buf, _) = lexed(src);
    (1..buf.size() as i32 - 1)
        .map(|i| {
            let t = TokenIndex::new(i);
            (buf.get_kind(t), buf.get_token_text(t).into_owned(), buf.get_line(t).value())
        })
        .collect()
}

mod block_comments {
    use super::*;

    #[test]
    fn a_comment_on_one_line() {
        let t = tokens("a /* x */ b\nc\n");
        assert_eq!(t.iter().map(|t| t.1.as_str()).collect::<Vec<_>>(), ["a", "b", "c"]);
    }

    #[test]
    fn a_comment_across_lines_is_skipped_once() {
        let t = tokens("a\n/* first\n   second\n   third */\nb\n");
        // nothing inside the comment is lexed, and what follows is on its own line
        assert_eq!(t.iter().map(|t| t.1.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(t[0].2, 0);
        assert_eq!(t[1].2, 4);
    }

    #[test]
    fn code_after_the_end_of_a_multi_line_comment_keeps_its_line() {
        let t = tokens("/* one\n two */ x y\nz\n");
        assert_eq!(t.iter().map(|t| (t.1.as_str(), t.2)).collect::<Vec<_>>(), [("x", 1), ("y", 1), ("z", 2)]);
    }

    #[test]
    fn nested_comments() {
        let t = tokens("a /* outer\n /* inner\n */ still outer\n */ b\n");
        assert_eq!(t.iter().map(|t| (t.1.as_str(), t.2)).collect::<Vec<_>>(), [("a", 0), ("b", 3)]);
    }

    #[test]
    fn lines_inside_a_comment_have_their_indent() {
        let (buf, _) = lexed("a\n/* x\n    y\n\t z */\nb\n");
        let indent = |line| buf.get_line_info(dark_lang_common::lexer::token_buffer::LineIndex::new(line)).indent;
        assert_eq!((indent(2), indent(3)), (4, 2));
    }

    #[test]
    fn comments_are_recorded_once() {
        let (buf, _) = lexed("a\n/* x\n y */\nb\n");
        assert_eq!(buf.comments.len(), 1);
    }
}

mod unterminated {
    use super::*;

    #[test]
    fn an_unterminated_block_comment_is_reported_and_ends_the_file() {
        let (buf, capture) = lexed("a\n/* never closed\nb\n");
        assert!(buf.has_error());
        assert!(capture.take().contains("error"));
        let kinds: Vec<_> = (0..buf.size() as i32).map(|i| buf.get_kind(TokenIndex::new(i))).collect();
        assert_eq!(kinds, [IrTokenKind::FileStart, IrTokenKind::Identifier, IrTokenKind::FileEnd]);
    }
}

#[test]
fn zz_print_shapes() {
    use crate::testing::convert::run;
    let src = std::fs::read_to_string("/tmp/shapes.dil").unwrap();
    let c = run(&src);
    eprintln!("DIAG {}", c.diagnostics);
    let m = &c.module;
    for (id, r) in m.regions.iter() {
        eprintln!(
            "REGION {} kind={:?} parent={} blocks={:?}",
            dark_lang_adt::arena::ArenaKey::index(id),
            r.kind,
            m.get_string(m.op(r.parent).name),
            r.blocks.iter().map(|b| (m.get_ident(m.block(*b).label), m.block(*b).args.iter().map(|a| m.get_ident(m.value(*a).name)).collect::<Vec<_>>())).collect::<Vec<_>>()
        );
    }
    for (id, op) in m.ops.iter() {
        let attrs = match c.ctx.get_attr(op.attrs) {
            Some(crate::parser::ir::attr::AttrValue::Dict(items, _)) => items
                .iter()
                .map(|(k, v)| format!("{}={:?}", m.get_string(*k), c.ctx.get_attr(*v)))
                .collect::<Vec<_>>()
                .join(", "),
            _ => String::new(),
        };
        let ty = |v: crate::parser::ir::ids::ValueId| {
            let mut s = String::new();
            let _ = crate::parser::ir::dumper::Writer::new(&mut s).write_type(&c.ctx, m, m.value(v).ty);
            s
        };
        eprintln!(
            "OP {} {} flags={:?} sym={} operands={:?} results={:?} regions={} succ={} payload={:?}\n   ATTRS {}",
            dark_lang_adt::arena::ArenaKey::index(id),
            m.get_string(op.name),
            op.flags,
            if op.sym_name.is_valid() { m.get_ident(op.sym_name) } else { "" },
            op.operands.iter().map(|u| ty(u.value)).collect::<Vec<_>>(),
            op.results.iter().map(|(v, _)| ty(*v)).collect::<Vec<_>>(),
            op.regions.len(),
            op.successors.len(),
            op.payload,
            attrs
        );
    }
}
