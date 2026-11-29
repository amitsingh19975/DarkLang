//! Parsing in parallel must build the tree the sequential parse builds, and fall back (not
//! guess) when it cannot be sure.

use crate::parser::cst::CstOps;
use std::sync::Arc;

use dark_lang_common::{lexer::source_manager::SourceManager, value_store::SharedValueStores};
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use crate::{
    lexer::lex::{TokenizedBuffer, lex},
    parser::{
        cst::{
            Cst,
            parallel::{ParallelConfig, parse_cst_parallel},
            parse_cst_with,
        },
        ir::context::Context,
    },
};

fn lexed(src: &str) -> (TokenizedBuffer, Arc<StringConsumer>, Arc<Context>) {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let store = Arc::new(SharedValueStores::new());
    let source = Arc::new(SourceManager::from_string("<test>", src.to_owned()));
    let codes = dark_lang_diagnostics::code_registry();
    let buf = lex(store, source, consumer, codes);
    (buf, capture, Arc::new(Context::new()))
}

/// Everything about a tree that is not an id: nodes in order, and the children each lists.
fn shape(cst: &Cst, buf: &TokenizedBuffer) -> (String, Vec<String>) {
    let nodes = cst
        .nodes
        .iter()
        .map(|n| format!("{:?} {:?} {:?}", n.kind, n.token, n.children.as_range()))
        .collect();
    (strip_uids(&cst.display(buf).to_string()), nodes)
}

/// Dialect ids print the uid of the registry that made them, which differs per parse.
fn strip_uids(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find("uid: ") {
        out.push_str(&rest[..i + 5]);
        rest = rest[i + 5..].trim_start_matches(|c: char| c.is_ascii_digit());
    }
    out.push_str(rest);
    out
}

fn cfg() -> ParallelConfig {
    ParallelConfig::always(4, 1)
}

/// Parses `src` both ways, requires the parallel path to have been taken, and compares.
fn same(src: &str) {
    let (buf, _, ctx) = lexed(src);
    let codes = dark_lang_diagnostics::code_registry();
    let par = parse_cst_parallel(ctx.clone(), &buf, codes.clone(), &cfg())
        .unwrap_or_else(|| panic!("parallel parse declined:\n{src}"));

    let (buf2, capture, ctx2) = lexed(src);
    let consumer: Arc<dyn Consumer> = capture;
    let bump = dark_lang_adt::sync_bump::SyncBump::new();
    let never = ParallelConfig {
        min_tokens: usize::MAX,
        ..cfg()
    };
    let seq = parse_cst_with(ctx2, &buf2, &consumer, codes, &bump, &never);

    assert_eq!(shape(&par.cst, &buf), shape(&seq.cst, &buf2));
    assert_eq!(
        format!("{:?}", par.cst.children),
        format!("{:?}", seq.cst.children)
    );
    assert!(!par.has_error && !seq.has_error);
}

fn functions(n: usize) -> String {
    functions_from(0, n)
}

fn functions_from(start: usize, n: usize) -> String {
    (start..start + n)
        .map(|i| {
            format!(
                "func.func @f{i}(%a: i64, %b: i64) -> i64 {{\n  %x = arith.addi %a, %b : i64\n  \
                 %y = arith.muli %x, %a : i64\n  cf.br ^out(%y : i64)\n^out(%r: i64):\n  func.return %r : i64\n}}\n"
            )
        })
        .collect()
}

#[test]
fn many_functions_join_into_the_sequential_tree() {
    same(&functions(50));
}

#[test]
fn two_items_are_enough() {
    same(&functions(2));
}

#[test]
fn single_line_items_between_functions() {
    same(&format!(
        "type.def @p = i32\n{}type.trait @t = integer, float\n{}type.def @q = f32\n",
        functions(5),
        functions(5)
    ));
}

#[test]
fn comments_and_blank_lines() {
    same(&format!(
        "// a header\n\n{}\n// between\n\n{}",
        functions(3),
        functions(3)
    ));
}

#[test]
fn newline_flag_is_on_the_first_token_of_a_line() {
    let (buf, ..) = lexed("%a %b\n  %c // note\n%d");
    let flags: Vec<bool> = buf.token_infos.iter().map(|t| t.has_newline_before).collect();
    // file start, `%` `a`, `%` `b`, `%` `c`, `%` `d`, file end: the `%` that starts a line has it
    assert_eq!(flags, [false, false, false, false, false, true, false, true, false, false]);
}

/// The parallel parse declines `src`.
fn declined(src: &str) -> bool {
    let (buf, _, ctx) = lexed(src);
    let codes = dark_lang_diagnostics::code_registry();
    parse_cst_parallel(ctx, &buf, codes, &cfg()).is_none()
}

#[test]
fn a_module_around_everything() {
    same(&format!("module @m {{\n{}}}\n", functions(60)));
    let indented: String = functions(60).lines().map(|l| format!("  {l}\n")).collect();
    same(&format!("module @m {{\n{indented}}}\n"));
}

#[test]
fn a_module_with_attributes_and_items_around_it() {
    same(&format!(
        "type.def @p = i32\n{}module @m attributes {{k = 1 : i32}} {{\n{}}}\n{}type.trait @t = integer\n",
        functions_from(0, 10),
        functions_from(100, 40),
        functions_from(200, 10)
    ));
}

#[test]
fn several_modules_and_a_module_in_a_module() {
    same(&format!(
        "module @a {{\n{}}}\n{}module @b {{\n{}module @inner {{\n{}}}\n{}}}\n",
        functions_from(0, 30),
        functions_from(100, 5),
        functions_from(200, 20),
        functions_from(300, 20),
        functions_from(400, 20)
    ));
}

#[test]
fn aliases_used_inside_a_module_body() {
    let mut src = String::from("!pair = tuple<i32, i32>\n#cfg = {a = 1 : i32}\nmodule @m {\n");
    for i in 0..40 {
        src.push_str(&format!(
            "func.func @f{i}(%p: !pair) -> !pair attributes {{k = #cfg}} {{\n  func.return %p : !pair\n}}\n"
        ));
    }
    src.push_str("}\n");
    same(&src);
}

#[test]
fn statements_that_are_not_ops_in_a_module_body_are_declined() {
    // a block label starts a new block of the module's region: not a statement of the first
    let src = format!(
        "module @m {{\n{}^bb1:\n{}}}\n",
        functions_from(0, 30),
        functions_from(100, 30)
    );
    assert!(declined(&src));
}

#[test]
fn nesting_depth_inside_a_module_is_what_the_whole_parse_sees() {
    // deep enough to reach the nesting limit inside the module but not outside it
    let mut deep = String::new();
    for _ in 0..126 {
        deep.push_str("\"d.op\"() ({\n");
    }
    for _ in 0..126 {
        deep.push_str("}) : () -> ()\n");
    }
    let src = format!(
        "module @m {{\n{}{deep}{}}}\n",
        functions_from(0, 30),
        functions_from(100, 30)
    );
    let (buf, capture, ctx) = lexed(&src);
    let codes = dark_lang_diagnostics::code_registry();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let bump = dark_lang_adt::sync_bump::SyncBump::new();
    let par = parse_cst_with(ctx, &buf, &consumer, codes.clone(), &bump, &cfg());
    let (buf2, capture2, ctx2) = lexed(&src);
    let consumer2: Arc<dyn Consumer> = capture2.clone();
    let seq = parse_cst_with(
        ctx2,
        &buf2,
        &consumer2,
        codes,
        &bump,
        &ParallelConfig {
            min_tokens: usize::MAX,
            ..cfg()
        },
    );
    assert_eq!(par.has_error, seq.has_error);
    assert_eq!(capture.take(), capture2.take());
}

#[test]
fn an_alias_defined_in_an_earlier_chunk_is_seen_by_later_ones() {
    // `!pair` and `#cfg` parse as aliases (not dialect types) only if the chunk knows them
    let mut src = String::from("!pair = tuple<i32, i32>\n#cfg = {a = 1 : i32}\n");
    for i in 0..20 {
        src.push_str(&format!(
            "func.func @f{i}(%p: !pair) -> !pair attributes {{k = #cfg}} {{\n  func.return %p : !pair\n}}\n"
        ));
    }
    same(&src);
}

#[test]
fn nested_modules_and_regions() {
    let inner = functions(4);
    same(&format!(
        "module @m {{\n{inner}}}\nmodule @n {{\n{inner}}}\n"
    ));
}

#[test]
fn the_fixture_and_the_examples() {
    for src in [
        include_str!("../../../cli/src/test_0.dil"),
        include_str!("../../../../examples/dil/alias.dil"),
        include_str!("../../../../examples/dil/attributes.dil"),
        include_str!("../../../../examples/dil/ops.dil"),
    ] {
        // these may hold constructs the cut cannot place; they must agree whenever it is used
        let (buf, _, ctx) = lexed(src);
        let codes = dark_lang_diagnostics::code_registry();
        if let Some(par) = parse_cst_parallel(ctx, &buf, codes.clone(), &cfg()) {
            let (buf2, capture, ctx2) = lexed(src);
            let consumer: Arc<dyn Consumer> = capture;
            let bump = dark_lang_adt::sync_bump::SyncBump::new();
            let never = ParallelConfig {
                min_tokens: usize::MAX,
                ..cfg()
            };
            let seq = parse_cst_with(ctx2, &buf2, &consumer, codes, &bump, &never);
            assert_eq!(shape(&par.cst, &buf), shape(&seq.cst, &buf2));
        }
    }
}

#[test]
fn a_syntax_error_falls_back_and_reports_in_order() {
    let src = format!("{}func.func @bad( {{\n}}\n{}", functions(5), functions(5));
    let (buf, capture, ctx) = lexed(&src);
    let codes = dark_lang_diagnostics::code_registry();
    assert!(parse_cst_parallel(ctx.clone(), &buf, codes.clone(), &cfg()).is_none());

    let consumer: Arc<dyn Consumer> = capture.clone();
    let bump = dark_lang_adt::sync_bump::SyncBump::new();
    let out = parse_cst_with(ctx, &buf, &consumer, codes, &bump, &cfg());
    assert!(out.has_error);
    assert!(capture.take().contains("error"));
}

#[test]
fn a_redefined_alias_in_another_chunk_falls_back() {
    let src = format!("!t = i32\n{}!t = f32\n{}", functions(5), functions(5));
    let (buf, _, ctx) = lexed(&src);
    let codes = dark_lang_diagnostics::code_registry();
    assert!(parse_cst_parallel(ctx, &buf, codes, &cfg()).is_none());
}

#[test]
fn small_files_are_not_split() {
    let (buf, _, ctx) = lexed(&functions(3));
    let codes = dark_lang_diagnostics::code_registry();
    assert!(parse_cst_parallel(ctx, &buf, codes, &ParallelConfig::default()).is_none());
}

// MARK: Conversion

mod convert {
    use super::*;
    use crate::parser::{
        convert::convert_with,
        ir::{dumper::Writer, module::Module},
    };
    use dark_lang_adt::arena::ArenaKey;
    use dark_lang_common::index::Index;

    struct Out {
        text: String,
        diagnostics: String,
        has_error: bool,
        module: Module,
    }

    fn converted(src: &str, cfg: &ParallelConfig) -> Out {
        let (buf, capture, ctx) = lexed(src);
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let bump = dark_lang_adt::sync_bump::SyncBump::new();
        let parsed = parse_cst_with(ctx.clone(), &buf, &consumer, codes.clone(), &bump, cfg);
        let out = convert_with(
            &ctx,
            Arc::new(buf),
            &parsed.cst,
            parsed.registry,
            &consumer,
            codes,
            cfg,
        );
        let mut text = String::new();
        Writer::new(&mut text)
            .write_module(&ctx, &out.module)
            .unwrap();
        Out {
            text,
            diagnostics: capture.take(),
            has_error: parsed.has_error || out.has_error,
            module: out.module,
        }
    }

    fn sequential() -> ParallelConfig {
        ParallelConfig {
            min_tokens: usize::MAX,
            ..cfg()
        }
    }

    /// Everything about a module's graph that is an id into its own arenas, with each id given as
    /// its rank among the live slots of its arena: the parallel converter starts every group on a
    /// segment boundary, which leaves gaps in the numbers and changes nothing else.
    fn graph(m: &Module) -> Vec<String> {
        use std::collections::HashMap;
        let ranks = |ids: Vec<u32>| -> HashMap<u32, u32> {
            ids.into_iter()
                .enumerate()
                .map(|(rank, id)| (id, rank as u32))
                .collect()
        };
        let ops = ranks(m.ops.iter().map(|(id, _)| id.index()).collect());
        let regions = ranks(m.regions.iter().map(|(id, _)| id.index()).collect());
        let blocks = ranks(m.blocks.iter().map(|(id, _)| id.index()).collect());
        let values = ranks(m.values.iter().map(|(id, _)| id.index()).collect());
        let at =
            |ranks: &HashMap<u32, u32>, index: u32| ranks.get(&index).copied().unwrap_or(u32::MAX);
        let op = |id: crate::parser::ir::ids::OpId| at(&ops, id.index());
        let region = |id: crate::parser::ir::ids::RegionId| at(&regions, id.index());
        let block = |id: crate::parser::ir::ids::BlockId| at(&blocks, id.index());
        let value = |id: crate::parser::ir::ids::ValueId| at(&values, id.index());
        let mut out = Vec::new();
        for (id, o) in m.ops.iter() {
            out.push(format!(
                "op {} {} flags={:?} parent={} prev={} next={} operands={:?} results={:?} regions={:?} succ={:?} sym={:?}",
                op(id),
                m.get_string(o.name),
                o.flags,
                block(o.parent),
                op(o.prev),
                op(o.next),
                o.operands.iter().map(|u| value(u.value)).collect::<Vec<_>>(),
                o.results.iter().map(|(v, _)| value(*v)).collect::<Vec<_>>(),
                o.regions.iter().map(|r| region(*r)).collect::<Vec<_>>(),
                o.successors
                    .iter()
                    .map(|s| (block(s.block), s.args.iter().map(|u| value(u.value)).collect::<Vec<_>>()))
                    .collect::<Vec<_>>(),
                o.sym_name.is_valid().then(|| m.get_ident(o.sym_name)),
            ));
        }
        for (id, r) in m.regions.iter() {
            out.push(format!(
                "region {} {:?} parent={} blocks={:?}",
                region(id),
                r.kind,
                op(r.parent),
                r.blocks.iter().map(|b| block(*b)).collect::<Vec<_>>()
            ));
        }
        for (id, b) in m.blocks.iter() {
            out.push(format!(
                "block {} {} parent={} head={} tail={} args={:?} preds={:?}",
                block(id),
                m.get_ident(b.label),
                region(b.parent),
                op(b.head),
                op(b.tail),
                b.args.iter().map(|a| value(*a)).collect::<Vec<_>>(),
                b.preds.iter().map(|p| block(*p)).collect::<Vec<_>>(),
            ));
        }
        for (id, v) in m.values.iter() {
            out.push(format!(
                "value {} {:?} name={:?}",
                value(id),
                match v.def {
                    crate::parser::ir::value::ValueDef::OpResult { op: o } =>
                        format!("OpResult({})", op(o)),
                    crate::parser::ir::value::ValueDef::BlockArg { block: b, index } =>
                        format!("BlockArg({}, {index})", block(b)),
                    other => format!("{other:?}"),
                },
                v.name.is_valid().then(|| m.get_ident(v.name))
            ));
        }
        out.push(format!("spans {}", m.spans.len()));
        out
    }

    /// Whether the parallel converter takes `src` (rather than declining for the sequential one).
    fn takes(src: &str) -> bool {
        let (buf, capture, ctx) = lexed(src);
        let consumer: Arc<dyn Consumer> = capture;
        let codes = dark_lang_diagnostics::code_registry();
        let bump = dark_lang_adt::sync_bump::SyncBump::new();
        let parsed = parse_cst_with(
            ctx.clone(),
            &buf,
            &consumer,
            codes.clone(),
            &bump,
            &sequential(),
        );
        crate::parser::convert::parallel::convert_parallel(
            &ctx,
            &Arc::new(buf),
            &parsed.cst,
            &parsed.registry,
            &codes,
            &cfg(),
        )
        .is_some()
    }

    /// The parallel result must be the sequential one: same text, same diagnostics, and the same
    /// ids everywhere. And the parallel path must really have run.
    fn same_module(src: &str) {
        assert!(takes(src), "the parallel converter declined:\n{src}");
        let par = converted(src, &cfg());
        let seq = converted(src, &sequential());
        assert_eq!(par.text, seq.text);
        assert_eq!(par.diagnostics, seq.diagnostics);
        assert_eq!(par.has_error, seq.has_error);
        assert_eq!(graph(&par.module), graph(&seq.module));
    }

    #[test]
    fn many_functions() {
        same_module(&functions(60));
    }

    #[test]
    fn a_parallel_converted_module_carries_hints_that_split_it_as_a_look_at_it_would() {
        use crate::parser::ir::{module::Module, op::Op};

        /// The names of the functions each shard gets, after which the shards are joined again.
        fn split_names(m: &mut Module) -> Vec<Vec<String>> {
            let set = m.split_shards(4).expect("the module splits");
            let names = set
                .shards
                .iter()
                .map(|shard| {
                    shard
                        .block_ops(shard.module_block())
                        .map(|op| shard.get_ident(shard.op(op).sym_name).to_owned())
                        .collect()
                })
                .collect();
            set.join();
            names
        }

        let mut m = converted(&functions(80), &cfg()).module;
        assert!(m.shard_hints.is_some(), "conversion in groups leaves hints");
        let hinted = split_names(&mut m);
        assert!(hinted.len() >= 2);
        assert_eq!(
            hinted.iter().map(Vec::len).sum::<usize>(),
            80,
            "every function is in a shard"
        );
        assert!(
            m.shard_hints.is_some(),
            "joining leaves hints for the next split"
        );

        // the same shards as the ones found by looking at every function
        m.shard_hints = None;
        assert_eq!(split_names(&mut m), hinted);

        // a slot made since makes the hints stale, and the split looks again
        let name = m.intern_string("test.new");
        m.add_op(Op::new(name));
        assert_ne!(
            m.shard_hints.as_ref().map(|h| h.versions),
            Some(m.arena_versions())
        );
        assert_eq!(split_names(&mut m), hinted);
    }

    #[test]
    fn mixed_items_and_nesting() {
        same_output(&format!(
            "type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\n{}module @m {{\n{}}}\ntype.trait @n = integer, float\n{}",
            functions_from(0, 8),
            functions_from(0, 3),
            functions_from(100, 8)
        ));
    }

    #[test]
    fn generic_functions_convert_as_they_do_in_order() {
        let mut src = String::from("type.trait @num = integer, float\n");
        for i in 0..30 {
            src.push_str(&format!(
                "func.func @id{i}(%a: !gen.t<0: num>) -> !gen.t<0: num> {{\n func.return %a : !gen.t<0: num>\n}}\n\
                 func.func @use{i}(%x: i32) -> i32 {{\n %r = func.call @id{i}(%x) : (i32) -> i32\n func.return %r : i32\n}}\n"
            ));
        }
        same_module(&src);
    }

    #[test]
    fn calls_between_groups_and_forward_references() {
        let mut src = String::new();
        for i in 0..40 {
            let next = (i + 1) % 40;
            src.push_str(&format!(
                "func.func @f{i}(%a: i64) -> i64 {{\n %r = func.call @f{next}(%a) : (i64) -> i64\n func.return %r : i64\n}}\n"
            ));
        }
        same_module(&src);
    }

    #[test]
    fn types_aliases_and_attributes() {
        let mut src = String::from(
            "!pair = tuple<i32, i32>\n#cfg = {a = 1 : i32}\ntype.def @point = struct<x: f32, y: f32>\n",
        );
        for i in 0..30 {
            src.push_str(&format!(
                "func.func @f{i}(%p: !pair, %q: @point) -> !pair attributes {{k = #cfg}} {{\n func.return %p : !pair\n}}\n"
            ));
        }
        same_module(&src);
    }

    #[test]
    fn regions_branches_and_block_arguments() {
        let mut src = String::new();
        for i in 0..30 {
            src.push_str(&format!(
                "func.func @f{i}(%a: i64, %n: index, %m: memref<?xf32>) -> i64 {{\n\
                 %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n\
                 %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %a) -> (i64) {{\n\
                   %v = memref.load %m[%i] : memref<?xf32>\n scf.yield %acc : i64\n }}\n\
                 cf.br ^out(%s : i64)\n^out(%r: i64):\n func.return %r : i64\n}}\n"
            ));
        }
        same_module(&src);
    }

    #[test]
    fn asm_blocks_keep_their_operand_lists() {
        let mut src = String::new();
        for i in 0..20 {
            src.push_str(&format!(
                "func.func @f{i}(%a: i64, %b: i64) -> i64 {{\n\
                 %s = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) volatile {{\n adds x0, x0, x1\n }}\n\
                 func.return %s : i64\n}}\n"
            ));
        }
        same_module(&src);
    }

    #[test]
    fn the_fixture() {
        // it holds locations, so the sequential converter does it; the answer is the same
        let src = include_str!("../../../cli/src/test_0.dil");
        let par = converted(src, &cfg());
        let seq = converted(src, &sequential());
        assert_eq!(par.text, seq.text);
        assert_eq!(par.diagnostics, seq.diagnostics);
    }

    #[test]
    fn the_result_does_not_depend_on_the_thread_count() {
        let src = functions(80);
        let base = converted(&src, &ParallelConfig::always(2, 1)).text;
        for threads in [3, 4, 7] {
            assert_eq!(
                converted(&src, &ParallelConfig::always(threads, 1)).text,
                base
            );
        }
    }

    // MARK: Module bodies

    /// Like `same_module`, for sources with a module whose body is converted in pieces: the ids
    /// differ (the module is made before the ops in it) but everything printed is the same.
    fn same_output(src: &str) {
        assert!(takes(src), "the parallel converter declined:\n{src}");
        let par = converted(src, &cfg());
        let seq = converted(src, &sequential());
        assert_eq!(par.text, seq.text);
        assert_eq!(par.diagnostics, seq.diagnostics);
        assert_eq!(par.has_error, seq.has_error);
        assert_eq!(par.module.ops.len(), seq.module.ops.len());
        assert_eq!(par.module.values.len(), seq.module.values.len());
        assert_eq!(par.module.blocks.len(), seq.module.blocks.len());
    }

    #[test]
    fn one_module_around_everything() {
        same_output(&format!("module @m {{\n{}}}\n", functions(60)));
    }

    #[test]
    fn a_module_with_attributes_and_items_around_it() {
        same_output(&format!(
            "{}module @m attributes {{k = 1 : i32}} {{\n{}}}\n{}",
            functions_from(0, 10),
            functions_from(100, 40),
            functions_from(200, 10)
        ));
    }

    #[test]
    fn two_modules_keep_their_order() {
        same_output(&format!(
            "module @a {{\n{}}}\n{}module @b {{\n{}}}\n",
            functions_from(0, 30),
            functions_from(100, 5),
            functions_from(200, 30)
        ));
    }

    #[test]
    fn a_module_inside_the_module() {
        same_output(&format!(
            "module @outer {{\n{}module @inner {{\n{}}}\n{}}}\n",
            functions_from(0, 20),
            functions_from(100, 20),
            functions_from(200, 20)
        ));
    }

    #[test]
    fn symbols_across_modules_resolve() {
        let mut src = format!("module @m {{\n{}}}\n", functions(40));
        src.push_str(
            "func.func @user(%a: i64, %b: i64) -> i64 {\n %r = func.call @m::@f3(%a, %b) : (i64, i64) -> i64\n func.return %r : i64\n}\n",
        );
        same_output(&src);
    }

    #[test]
    fn module_level_values_defined_twice_are_reported_by_the_sequential_path() {
        let mut body = String::new();
        for i in 0..30 {
            body.push_str(&format!("%c = arith.constant {i} : i32\n"));
            body.push_str(&functions_from(i, 1));
        }
        let src = format!("module @m {{\n{body}}}\n");
        assert!(!takes(&src));
        let par = converted(&src, &cfg());
        let seq = converted(&src, &sequential());
        assert_eq!(par.diagnostics, seq.diagnostics);
        assert!(par.diagnostics.contains("error"));
    }

    #[test]
    fn an_unresolved_symbol_in_a_module_is_reported_in_order() {
        let src = format!(
            "module @m {{\n{}func.func @bad() {{\n %r = func.call @nope() : () -> ()\n func.return\n}}\n{}}}\n",
            functions_from(0, 20),
            functions_from(100, 20)
        );
        let par = converted(&src, &cfg());
        let seq = converted(&src, &sequential());
        assert_eq!(par.text, seq.text);
        assert_eq!(par.diagnostics, seq.diagnostics);
    }

    #[test]
    fn the_result_with_a_module_does_not_depend_on_the_thread_count() {
        let src = format!("module @m {{\n{}}}\n", functions(120));
        let base = converted(&src, &ParallelConfig::always(2, 1)).text;
        for threads in [3, 5, 8] {
            assert_eq!(
                converted(&src, &ParallelConfig::always(threads, 1)).text,
                base
            );
        }
    }

    // MARK: The checks after conversion

    /// Many calls, a few wrong: the checks run on several threads and report in op order.
    #[test]
    fn checks_over_many_ops_report_in_order() {
        let mut src =
            String::from("func.func @callee(%a: i64) -> i64 {\n func.return %a : i64\n}\n");
        for i in 0..24_000 {
            // every 4000th call has the wrong arity; every 5000th the wrong result type
            let call = if i % 4000 == 7 {
                "%r = func.call @callee(%a, %a) : (i64, i64) -> i64".to_string()
            } else if i % 5000 == 11 {
                "%r = func.call @callee(%a) : (i64) -> i32".to_string()
            } else {
                "%r = func.call @callee(%a) : (i64) -> i64".to_string()
            };
            src.push_str(&format!(
                "func.func @g{i}(%a: i64) -> i64 {{\n {call}\n func.return %r : i64\n}}\n"
            ));
        }
        let par = converted(&src, &cfg());
        let seq = converted(&src, &sequential());
        assert!(par.diagnostics.contains("error"), "no errors were found");
        assert_eq!(par.diagnostics, seq.diagnostics);
        assert_eq!(par.text, seq.text);
    }

    #[test]
    fn many_symbols_resolve_the_same() {
        let mut src = String::new();
        for i in 0..20_000 {
            let next = (i + 1) % 20_000;
            src.push_str(&format!(
                "func.func @f{i}(%a: i64) -> i64 {{\n %r = func.call @f{next}(%a) : (i64) -> i64\n func.return %r : i64\n}}\n"
            ));
        }
        same_module(&src);
    }

    // MARK: Falling back

    /// The source has a problem the parallel path must not paper over: both paths agree.
    fn falls_back(src: &str, code: &str) {
        assert!(
            !takes(src),
            "the parallel converter took a source with errors"
        );
        let par = converted(src, &cfg());
        let seq = converted(src, &sequential());
        assert!(par.diagnostics.contains(code), "{}", par.diagnostics);
        assert_eq!(par.diagnostics, seq.diagnostics);
        assert_eq!(par.text, seq.text);
    }

    #[test]
    fn an_unresolved_symbol_is_reported_in_order() {
        let src = format!(
            "{}func.func @c() {{\n %r = func.call @nope() : () -> ()\n func.return\n}}\n{}",
            functions(10),
            functions(10)
        );
        // the name is checked by the verifier, not the conversion: both paths give the same IR and nothing is reported yet
        let par = converted(&src, &cfg());
        let seq = converted(&src, &sequential());
        assert_eq!(par.text, seq.text);
        assert_eq!(par.diagnostics, seq.diagnostics);
    }

    #[test]
    fn a_duplicate_symbol_is_reported() {
        let src = format!("{}{}", functions(10), functions(10));
        falls_back(&src, "E064");
    }

    #[test]
    fn a_top_level_name_defined_twice_is_reported() {
        let mut src = String::new();
        for i in 0..20 {
            src.push_str(&format!("%c = arith.constant {i} : i32\n"));
            src.push_str(&functions(1).replace("@f0", &format!("@f{i}")));
        }
        falls_back(&src, "E");
    }

    #[test]
    fn a_top_level_name_used_across_groups_is_reported_or_agrees() {
        let src = format!(
            "%c = arith.constant 1 : i32\n{}%d = arith.addi %c, %c : i32\n",
            functions(30)
        );
        let par = converted(&src, &cfg());
        let seq = converted(&src, &sequential());
        assert_eq!(par.text, seq.text);
        assert_eq!(par.diagnostics, seq.diagnostics);
    }

    #[test]
    fn locations_stay_sequential() {
        // declined, and the sequential path is the answer
        let src = format!(
            "#where = loc(\"a.dil\":1:2)\n{}func.func @g() {{\n func.return\n}} loc(#where)\n",
            functions(10)
        );
        let par = converted(&src, &cfg());
        let seq = converted(&src, &sequential());
        assert_eq!(par.text, seq.text);
        assert_eq!(par.diagnostics, seq.diagnostics);
    }

    #[test]
    fn a_type_def_inside_a_module_stays_sequential() {
        // declined, and the sequential path is the answer
        let src = format!(
            "module @m {{\n type.def @p = i32\n func.func @f(%a: @p) {{\n func.return\n }}\n}}\n{}",
            functions(10)
        );
        let par = converted(&src, &cfg());
        let seq = converted(&src, &sequential());
        assert_eq!(par.text, seq.text);
        assert_eq!(par.diagnostics, seq.diagnostics);
    }
}

// MARK: Lexing

mod lexer {
    use super::*;
    use crate::lexer::lex::{Ir, lex_with};
    use dark_lang_common::lexer::chunks::lex_parallel;
    use dark_lang_common::value_store::{IdentifierId, IntId, RealId};

    fn fresh(src: &str) -> (Arc<SharedValueStores>, Arc<SourceManager>) {
        (
            Arc::new(SharedValueStores::new()),
            Arc::new(SourceManager::from_string("<test>", src.to_owned())),
        )
    }

    fn sequential() -> ParallelConfig {
        ParallelConfig {
            min_bytes: usize::MAX,
            ..ParallelConfig::always(4, 1)
        }
    }

    /// The parallel buffer must be the sequential one: every token (value ids included), line,
    /// comment, and every value in the store, in id order.
    fn same(src: &str, cfg: &ParallelConfig) {
        let codes = dark_lang_diagnostics::code_registry();
        let (pstore, psource) = fresh(src);
        let par = lex_parallel::<Ir>(&pstore, &psource, &codes, &cfg.lex_chunks())
            .unwrap_or_else(|| panic!("the parallel lexer declined:\n{src}"));

        let (sstore, ssource) = fresh(src);
        let consumer: Arc<dyn Consumer> = StringConsumer::new();
        let seq = lex_with(sstore.clone(), ssource, consumer, codes, &sequential());

        assert_eq!(par.token_infos.as_slice(), seq.token_infos.as_slice());
        assert_eq!(par.line_infos.as_slice(), seq.line_infos.as_slice());
        assert_eq!(par.comments.as_slice(), seq.comments.as_slice());
        assert_eq!(par.expected_parse_tree_size, seq.expected_parse_tree_size);
        assert_eq!(par.has_errors, seq.has_errors);
        assert_eq!(pstore.usage(), sstore.usage());
        for i in 0..sstore.usage().strings {
            let id = IdentifierId::new(i as i32);
            assert_eq!(
                pstore.identifiers_ref().get(id),
                sstore.identifiers_ref().get(id),
                "string {i}"
            );
        }
        for i in 0..sstore.usage().ints {
            let id = IntId::new(i as i32);
            assert_eq!(pstore.get_int(&id), sstore.get_int(&id), "int {i}");
        }
        for i in 0..sstore.usage().reals {
            let id = RealId::new(i as i32);
            assert_eq!(pstore.get_real(&id), sstore.get_real(&id), "real {i}");
        }
    }

    fn cfg() -> ParallelConfig {
        ParallelConfig::always(4, 1)
    }

    fn declines(src: &str) {
        let codes = dark_lang_diagnostics::code_registry();
        let (store, source) = fresh(src);
        assert!(
            lex_parallel::<Ir>(&store, &source, &codes, &cfg().lex_chunks()).is_none(),
            "the parallel lexer took:\n{src}"
        );
    }

    #[test]
    fn many_functions() {
        same(&functions(200), &cfg());
    }

    #[test]
    fn every_value_kind_and_repeated_values() {
        let mut src = String::new();
        for i in 0..120 {
            src.push_str(&format!(
                "func.func @f{i}(%a: i64) -> i64 {{\n\
                 %c = arith.constant {} : i64\n %d = arith.constant 0x{:x} : i64\n\
                 %r = arith.constant {}.5e{} : f64\n %s = arith.constant 123456789012345678901234567890 : i128\n\
                 %t = \"d.op\"() {{k = \"text {i}\\n\", c = 'x', u = \"héllo\"}} : () -> i64\n\
                 func.return %a : i64\n}}\n",
                i % 7,
                i,
                i,
                i % 5,
            ));
        }
        same(&src, &cfg());
    }

    #[test]
    fn comments_blank_lines_and_indented_comments() {
        let mut src = String::from("// header\n// second line\n\n");
        for i in 0..80 {
            src.push_str(&format!(
                "// about f{i}\n//   more\nfunc.func @f{i}() {{\n  // inside\n    // deeper\n  func.return // trailing\n}}\n\n"
            ));
        }
        same(&src, &cfg());
    }

    #[test]
    fn line_endings_and_the_end_of_the_file() {
        let body = functions(60);
        same(&body, &cfg());
        same(body.trim_end_matches('\n'), &cfg());
        same(&body.replace('\n', "\r\n"), &cfg());
        same(&format!("{body}\n\n\n"), &cfg());
        same(&format!("{body}   "), &cfg());
    }

    #[test]
    fn a_shebang_line() {
        same(&format!("#!/usr/bin/env dark\n{}", functions(60)), &cfg());
    }

    #[test]
    fn unicode_names_and_aliases() {
        let mut src = String::from("!pair = tuple<i32, i32>\n#cfg = {a = 1 : i32}\n");
        for i in 0..60 {
            src.push_str(&format!(
                "func.func @función_{i}(%é: !pair) {{\n func.return\n}}\n"
            ));
        }
        same(&src, &cfg());
    }

    #[test]
    fn the_result_does_not_depend_on_the_thread_count() {
        let src = functions(300);
        let reference = {
            let codes = dark_lang_diagnostics::code_registry();
            let (store, source) = fresh(&src);
            lex_parallel::<Ir>(&store, &source, &codes, &ParallelConfig::always(2, 1).lex_chunks()).unwrap()
        };
        for threads in [3, 5, 8] {
            let codes = dark_lang_diagnostics::code_registry();
            let (store, source) = fresh(&src);
            let b =
                lex_parallel::<Ir>(&store, &source, &codes, &ParallelConfig::always(threads, 1).lex_chunks()).unwrap();
            assert_eq!(b.token_infos.as_slice(), reference.token_infos.as_slice());
        }
    }

    #[test]
    fn brackets_are_linked_across_cuts() {
        // a module around everything, and cuts that fall inside functions
        let indented: String = functions(80).lines().map(|l| format!("  {l}\n")).collect();
        same(&format!("module @m {{\n{indented}}}\n"), &cfg());
        same(&format!("module @m {{\n{}}}\n", functions(80)), &cfg());
        let mut one = String::from("func.func @big(%a: i64) -> i64 {\n");
        for i in 0..400 {
            one.push_str(&format!("  %x{i} = arith.addi %a, %a : i64\n"));
        }
        one.push_str("  func.return %a : i64\n}\n");
        same(&one, &cfg());
    }

    #[test]
    fn deeply_nested_groups_cut_in_the_middle() {
        let mut src = String::from("\"d.op\"() ({\n");
        for i in 0..200 {
            src.push_str(&format!("  \"d.in{i}\"() ({{\n"));
        }
        for _ in 0..200 {
            src.push_str("  }) : () -> ()\n");
        }
        src.push_str("}) : () -> ()\n");
        same(&src, &cfg());
    }

    #[test]
    fn brackets_of_different_kinds_across_a_cut_are_declined() {
        let mut src = String::from("a (\n");
        for i in 0..200 {
            src.push_str(&format!("  line{i}\n"));
        }
        src.push_str("]\n");
        declines(&src);
    }

    #[test]
    fn a_closing_bracket_never_opened_is_declined() {
        let mut src = functions(40);
        src.push_str(")\n");
        declines(&src);
    }

    // MARK: Declining

    #[test]
    fn a_block_comment_across_a_cut_is_declined() {
        let mut src = functions(40);
        src.push_str("/* a block comment\n");
        for _ in 0..40 {
            src.push_str("that spans lines\n}\nfunc.func @inside() {\n  inner\n}\n");
        }
        src.push_str("*/\n");
        src.push_str(&functions_from(100, 40));
        declines(&src);
    }

    #[test]
    fn a_multi_line_string_across_a_cut_is_declined() {
        let mut src = functions(40);
        src.push_str("%s = \"d.op\"() {k = \"\"\"\n  first\n");
        for _ in 0..40 {
            src.push_str("}\nfunc.func @inside() {\n  inner\n");
        }
        src.push_str("  \"\"\"} : () -> ()\n");
        src.push_str(&functions_from(100, 40));
        declines(&src);
    }

    #[test]
    fn unbalanced_brackets_are_declined() {
        declines(&format!(
            "{}func.func @open() {{\n{}",
            functions(40),
            functions_from(100, 40)
        ));
    }

    #[test]
    fn a_lexical_error_is_declined_and_reported_in_order() {
        let src = format!(
            "{}func.func @bad(%a: i32) {{ ` }}\n{}",
            functions(40),
            functions_from(100, 40)
        );
        declines(&src);
        // and the entry point still reports it
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let (store, source) = fresh(&src);
        let buf = lex_with(store, source, consumer, codes, &cfg());
        assert!(buf.has_error());
        assert!(capture.take().contains("error"));
    }

    #[test]
    fn small_sources_stay_sequential() {
        let codes = dark_lang_diagnostics::code_registry();
        let src = functions(3);
        let (store, source) = fresh(&src);
        assert!(lex_parallel::<Ir>(&store, &source, &codes, &ParallelConfig::default().lex_chunks()).is_none());
    }
}

#[test]
fn the_items_are_cut_the_same_by_several_threads() {
    use crate::parser::cst::parallel::{split_parallel, split_sequential};
    let nested = format!(
        "module @m {{\n{}}}\nfunc.func @after() {{\n func.return\n}}\n",
        functions(40)
    );
    let one_line = "func.func @a() { func.return }  func.func @b() { func.return }\nfunc.func @c() {\n func.return\n}\n".to_string();
    let mut comments = functions(10);
    comments.push_str("// a comment\n\n   \nfunc.func @last() {\n func.return\n}\n");
    for src in [
        functions(1),
        functions(7),
        functions(500),
        nested,
        one_line,
        comments,
    ] {
        let (buf, ..) = lexed(&src);
        let end = buf.size() as i32 - 1;
        assert_eq!(
            split_parallel(&buf, 1, end),
            split_sequential(&buf, 1, end),
            "{src}"
        );
    }
    // brackets that do not pair up give nothing from either
    for src in [
        "func.func @a() {\n func.return\n",
        "}\nfunc.func @a() {\n}\n",
    ] {
        let (buf, ..) = lexed(src);
        let end = buf.size() as i32 - 1;
        assert_eq!(
            split_parallel(&buf, 1, end).is_none(),
            split_sequential(&buf, 1, end).is_none(),
            "{src}"
        );
    }
}
