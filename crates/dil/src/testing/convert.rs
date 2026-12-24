//! CST -> IR conversion, checked through the dumper (`dump(convert(src))`) and by round trips:
//! dumping, reparsing and converting again must reach the same text.

use std::sync::Arc;

use dark_lang_common::lexer::source_manager::SourceManager;
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use super::*;
use crate::parser::{convert::convert, ir::dumper::Writer};

pub struct Converted {
    pub ctx: Arc<Context>,
    pub module: crate::parser::ir::module::Module,
    pub text: String,
    pub diagnostics: String,
    pub has_error: bool,
}

/// Parses and converts `src`; the text is the dump of the module. Parse and convert
/// diagnostics are both in `diagnostics`.
pub fn run(src: &str) -> Converted {
    run_with_dialects(src, &[Arc::new(dialect::TestDialect)])
}

/// Like [`run`], with one more dialect registered.
pub fn run_with(
    src: &str,
    extra: Arc<dyn crate::parser::ir::dialect::dialect::IrDialect>,
) -> Converted {
    run_with_dialects(src, &[Arc::new(dialect::TestDialect), extra])
}

pub(crate) fn run_with_dialects(
    src: &str,
    dialects: &[Arc<dyn crate::parser::ir::dialect::dialect::IrDialect>],
) -> Converted {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let ctx = Arc::new(Context::new());
    let store = ctx.value_store().clone();
    let source = Arc::new(SourceManager::from_string("<test>", src.to_owned()));
    let codes = dark_lang_diagnostics::code_registry();

    let buf = lex(store, source, consumer.clone(), codes.clone());
    // one context for both phases: dialect ids belong to its registry
    for d in dialects {
        ctx.register_dialect(d.clone());
    }
    let bump = dark_lang_adt::sync_bump::SyncBump::new();
    let parsed = parse_cst(ctx.clone(), &buf, &consumer, codes.clone(), &bump);

    let out = convert(
        &ctx,
        Arc::new(buf),
        &parsed.cst,
        parsed.registry,
        &consumer,
        codes,
    );
    let mut text = String::new();
    Writer::new(&mut text)
        .write_module(&ctx, &out.module)
        .unwrap();
    Converted {
        ctx,
        module: out.module,
        text,
        diagnostics: capture.take(),
        has_error: parsed.has_error || out.has_error,
    }
}

/// [`run`], and the structural verifier on the result: what the passes report (an unresolved symbol, `E063`) is reported by it, not by the conversion.
pub fn run_verified(src: &str) -> Converted {
    use crate::parser::{pass::PassManager, verify::StructuralVerifyPass};
    let mut c = run(src);
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.add(StructuralVerifyPass);
    let failed = manager
        .run(&c.ctx, &mut c.module, &consumer, &codes)
        .is_err();
    c.diagnostics.push_str(&capture.take());
    c.has_error |= failed;
    c
}

/// Converts, asserts no diagnostics, and returns the dump.
pub fn dump(src: &str) -> String {
    let c = run(src);
    assert!(
        !c.has_error && c.diagnostics.is_empty(),
        "unexpected diagnostics for {src:?}:\n{}",
        c.diagnostics
    );
    c.text
}

/// The dump must reparse and convert to itself.
pub fn round_trip(src: &str) -> String {
    let first = dump(src);
    let second = dump(&first);
    assert_eq!(first, second, "not a fixed point for {src:?}");
    first
}

fn has_code(c: &Converted, code: &str) -> bool {
    c.diagnostics.contains(&format!("error[{code}]"))
}

mod ops {
    use super::*;

    #[test]
    fn minimal() {
        assert_eq!(
            round_trip("\"d.op\"() : () -> ()"),
            "\"d.op\"() : () -> ()\n"
        );
    }

    #[test]
    fn operands_and_results() {
        let text = round_trip(
            "%a = \"d.c\"() : () -> i32\n%r = \"arith.addi\"(%a, %a) : (i32, i32) -> i32",
        );
        assert!(text.contains("%r = arith.addi %a, %a : i32"), "{text}");
    }

    #[test]
    fn numeric_value_names() {
        round_trip("%0 = \"d.c\"() : () -> i32\n\"d.u\"(%0) : (i32) -> ()");
    }

    #[test]
    fn result_groups() {
        let text = round_trip(
            "%r:2 = \"d.op\"() : () -> (i32, i64)\n\"d.u\"(%r#1, %r) : (i64, i32) -> ()",
        );
        assert!(text.contains("%r:2 = "), "{text}");
        assert!(text.contains("\"d.u\"(%r#1, %r#0)"), "{text}");
    }

    #[test]
    fn several_results_without_a_group() {
        round_trip("%a, %b = \"d.op\"() : () -> (i32, f32)\n\"d.u\"(%b, %a) : (f32, i32) -> ()");
    }

    #[test]
    fn unnamed_results_are_allowed() {
        let text = round_trip("\"d.op\"() : () -> i32");
        assert!(text.starts_with("\"d.op\"()"), "{text}");
    }

    #[test]
    fn forward_use_takes_its_type_from_the_signature() {
        let text = round_trip("\"d.op\"(%f) : (i32) -> ()\n%f = \"d.c\"() : () -> i32");
        assert!(text.contains("%f = \"d.c\"()"), "{text}");
    }

    #[test]
    fn regions_blocks_and_successors() {
        let text = round_trip(
            "\"d.op\"() ({ ^bb0(%x: i32): \"d.y\"(%x)[^bb1(%x)] : (i32) -> () \
             ^bb1(%y: i32): \"d.q\"() : () -> () }) : () -> ()",
        );
        assert!(text.contains("^bb0(%x: i32):"), "{text}");
        assert!(text.contains("[^bb1(%x)]"), "{text}");
    }

    #[test]
    fn entry_block_without_a_label() {
        round_trip("\"d.op\"() ({ \"d.y\"() : () -> () }) : () -> ()");
    }

    #[test]
    fn several_regions() {
        round_trip("\"d.if\"() ({ \"d.a\"() : () -> () }, { \"d.b\"() : () -> () }) : () -> ()");
    }

    #[test]
    fn values_of_enclosing_regions_are_visible() {
        round_trip(
            "%a = \"d.c\"() : () -> i32\n\"d.op\"() ({ \"d.u\"(%a) : (i32) -> () }) : () -> ()",
        );
    }

    #[test]
    fn module_op() {
        let text = round_trip("module @m { \"d.z\"() : () -> () }");
        assert!(text.starts_with("module @m {"), "{text}");
    }

    #[test]
    fn properties_and_attributes_merge() {
        let text = dump("\"d.op\"() <{p = 1}> {q = 2, p = 3} : () -> ()");
        assert!(text.contains("{p = 3, q = 2}"), "{text}");
    }

    #[test]
    fn locations() {
        for loc in [
            "loc(\"f\":1:2)",
            "loc(\"name\")",
            "loc(unknown)",
            "loc(callsite(\"a\":1:1 at \"b\":2:2))",
            "loc(fused[\"a\":1:1, unknown])",
        ] {
            let src = format!("\"d.op\"() : () -> () {loc}");
            let text = round_trip(&src);
            assert!(text.contains(loc), "{text}");
        }
    }
}

mod types {
    use super::*;

    fn ty(t: &str) -> String {
        round_trip(&format!("\"d.op\"() : () -> ({t})"))
    }

    #[test]
    fn scalars() {
        for t in ["i1", "i32", "i4096", "f16", "bf16", "f32", "f64", "index"] {
            assert!(ty(t).contains(&format!("-> ({t})")), "{t}");
        }
    }

    #[test]
    fn shaped() {
        for t in [
            "tensor<4x8xf32>",
            "tensor<4x?x1xf32>",
            "tensor<f32>",
            "memref<?x4xf32>",
            "vector<4xf32>",
            "vector<4x[4]xf32>",
            "vector<[4]xi8>",
        ] {
            assert!(ty(t).contains(&format!("-> ({t})")), "{t}");
        }
    }

    #[test]
    fn nested() {
        ty("tensor<2xvector<4xf32>>");
        ty("tuple<i32, tensor<2xf32>>");
        ty("complex<f32>");
        ty("tensor<2x!d.t<1>>");
    }

    #[test]
    fn function_types() {
        ty("(i32) -> i32");
        ty("(i32, f32) -> (i32, f32)");
        ty("() -> ()");
    }

    #[test]
    fn dialect_types() {
        assert!(ty("!d.t<1, 2>").contains("!d.t<1, 2>"));
        assert!(ty("!d.plain").contains("!d.plain"));
    }

    #[test]
    fn aliases_are_replaced() {
        let text = round_trip("!t = tensor<2x?xf32>;\n\"d.op\"() : () -> !t");
        assert!(text.contains("tensor<2x?xf32>"), "{text}");
        assert!(!text.contains("!t"), "{text}");
    }

    #[test]
    fn alias_used_before_its_definition() {
        let text = round_trip("\"d.op\"() : () -> !t\n!t = i32;");
        assert!(text.contains("-> (i32)"), "{text}");
    }

    #[test]
    fn alias_of_alias() {
        let text = round_trip("!a = i64;\n!b = tuple<!a, !a>;\n\"d.op\"() : () -> !b");
        assert!(text.contains("tuple<i64, i64>"), "{text}");
    }

    #[test]
    fn equal_types_are_one_type() {
        // same text through an alias and spelled out: the operand check passes
        dump("!t = i32;\n%a = \"d.c\"() : () -> !t\n\"d.u\"(%a) : (i32) -> ()");
    }
}

mod attrs {
    use super::*;

    fn attr(a: &str) -> String {
        round_trip(&format!("\"d.op\"() {{k = {a}}} : () -> ()"))
    }

    #[test]
    fn literals() {
        for a in ["1", "-3", "2.5", "-2.5", "\"x\"", "true", "false"] {
            assert!(attr(a).contains(&format!("k = {a}")), "{a}");
        }
    }

    #[test]
    fn typed_literals() {
        for a in ["4 : i8", "-1 : i32", "1.5 : f32", "255 : i8"] {
            assert!(attr(a).contains(&format!("k = {a}")), "{a}");
        }
    }

    #[test]
    fn containers() {
        assert!(attr("[1, 2, 3]").contains("k = [1, 2, 3]"));
        assert!(attr("[]").contains("k = []"));
        assert!(attr("{a = 1, b = [2]}").contains("k = {a = 1, b = [2]}"));
        assert!(attr("[[1], [2, 3]]").contains("[[1], [2, 3]]"));
    }

    #[test]
    fn units_and_bare_keys() {
        let text = round_trip("\"d.op\"() {flag, other} : () -> ()");
        assert!(text.contains("{flag, other}"), "{text}");
        attr("unit");
    }

    #[test]
    fn symbols() {
        let t =
            round_trip("\"d.def\"() {sym_name = \"f\"} : () -> ()\n\"d.op\"() {k = @f} : () -> ()");
        assert!(t.contains("k = @f"), "{t}");
        let t = round_trip(
            "module @a { module @b { \"d.def\"() {sym_name = \"c\"} : () -> () } }\n\
             \"d.op\"() {k = @a::@b::@c} : () -> ()",
        );
        assert!(t.contains("k = @a::@b::@c"), "{t}");
    }

    #[test]
    fn type_attributes() {
        assert!(attr("i32").contains("k = i32"));
        assert!(attr("tensor<2xf32>").contains("k = tensor<2xf32>"));
        assert!(attr("(i32) -> i32").contains("(i32) -> (i32)"));
    }

    #[test]
    fn dialect_attributes() {
        assert!(attr("#d.x<1, 2>").contains("k = #d.x<1, 2>"));
        assert!(attr("#d.plain").contains("k = #d.plain"));
    }

    #[test]
    fn attribute_aliases_are_replaced() {
        let text = round_trip("#a = [1, 2];\n\"d.op\"() {k = #a} : () -> ()");
        assert!(text.contains("k = [1, 2]"), "{text}");
        assert!(!text.contains("#a"), "{text}");
    }

    #[test]
    fn alias_of_alias_and_forward() {
        let text = round_trip("\"d.op\"() {k = #b} : () -> ()\n#b = #a;\n#a = 7;");
        assert!(text.contains("k = 7"), "{text}");
    }

    #[test]
    fn equal_attributes_are_one_attribute() {
        // dictionaries compare by content, so the same attribute through an alias matches
        let a = dump("#a = {x = 1};\n\"d.op\"() {k = #a} : () -> ()");
        let b = dump("\"d.op\"() {k = {x = 1}} : () -> ()");
        assert_eq!(a, b);
    }
}

mod dense {
    use super::*;

    fn dense(a: &str) -> String {
        round_trip(&format!("\"d.op\"() {{a = {a}}} : () -> ()"))
    }

    #[test]
    fn integer_lists() {
        assert!(
            dense("dense<[1, 2, 3]> : tensor<3xi32>").contains("dense<[1, 2, 3]> : tensor<3xi32>")
        );
    }

    #[test]
    fn nested_by_shape() {
        let t = dense("dense<[[1, 2], [3, 4]]> : tensor<2x2xi8>");
        assert!(t.contains("dense<[[1, 2], [3, 4]]>"), "{t}");
    }

    #[test]
    fn flat_list_for_a_matrix_is_accepted() {
        let t = dense("dense<[1, 2, 3, 4]> : tensor<2x2xi8>");
        assert!(t.contains("dense<[[1, 2], [3, 4]]>"), "{t}");
    }

    #[test]
    fn negative_and_boundary_values() {
        dense("dense<[-128, 127]> : tensor<2xi8>");
        dense("dense<[-1, 255]> : tensor<2xi8>");
    }

    #[test]
    fn floats() {
        let t = dense("dense<[[1.5, 2.0], [3.0, 4.25]]> : tensor<2x2xf32>");
        assert!(t.contains("dense<[[1.5, 2.0], [3.0, 4.25]]>"), "{t}");
        dense("dense<[0.5, -1.5]> : vector<2xf64>");
    }

    #[test]
    fn splats() {
        assert!(dense("dense<0> : tensor<1000xi32>").contains("dense<0> : tensor<1000xi32>"));
        assert!(dense("dense<1.5> : vector<4xf32>").contains("dense<1.5> : vector<4xf32>"));
    }

    #[test]
    fn a_list_of_equal_elements_is_a_splat() {
        let a = dump("\"d.op\"() {a = dense<[7, 7, 7]> : tensor<3xi32>} : () -> ()");
        let b = dump("\"d.op\"() {a = dense<7> : tensor<3xi32>} : () -> ()");
        assert_eq!(a, b);
    }

    #[test]
    fn big_data_is_one_blob() {
        let n = 5000;
        let items: Vec<String> = (0..n).map(|i| (i % 97).to_string()).collect();
        let src = format!(
            "\"d.op\"() {{a = dense<[{}]> : tensor<{n}xi32>}} : () -> ()",
            items.join(", ")
        );
        let first = round_trip(&src);
        assert!(first.contains(&format!("tensor<{n}xi32>")));
    }

    #[test]
    fn resources() {
        let t = dense("dense_resource<\"blob\"> : tensor<2xi32>");
        assert!(
            t.contains("dense_resource<\"blob\"> : tensor<2xi32>"),
            "{t}"
        );
    }

    #[test]
    fn element_count_mismatch() {
        let c = run("\"d.op\"() {a = dense<[1, 2]> : tensor<3xi32>} : () -> ()");
        assert!(has_code(&c, "E099"), "{}", c.diagnostics);
    }

    #[test]
    fn value_out_of_range() {
        let c = run("\"d.op\"() {a = dense<[300]> : tensor<1xi8>} : () -> ()");
        assert!(has_code(&c, "E089"), "{}", c.diagnostics);
    }

    #[test]
    fn dynamic_dims_are_rejected() {
        let c = run("\"d.op\"() {a = dense<[1]> : tensor<?xi8>} : () -> ()");
        assert!(c.has_error);
        assert!(has_code(&c, "E097"), "{}", c.diagnostics);
    }
}

mod errors {
    use super::*;

    fn only(src: &str, code: &str) {
        let c = run(src);
        assert!(
            has_code(&c, code),
            "expected {code} for {src:?}:\n{}",
            c.diagnostics
        );
        assert_eq!(
            c.diagnostics.matches("error[").count(),
            1,
            "one mistake, one diagnostic for {src:?}:\n{}",
            c.diagnostics
        );
    }

    #[test]
    fn unknown_type() {
        only("\"d.op\"() : () -> (wat)", "E096");
    }

    #[test]
    fn bad_integer_type() {
        only("\"d.op\"() : () -> (i0)", "E096");
    }

    #[test]
    fn invalid_shape() {
        only("\"d.op\"() : () -> (tensor<[4]xf32>)", "E097");
    }

    #[test]
    fn undefined_value() {
        only("\"d.op\"(%a) : (i32) -> ()", "E054");
    }

    #[test]
    fn duplicate_definition() {
        only(
            "%a = \"d.c\"() : () -> i32\n%a = \"d.c\"() : () -> i32",
            "E053",
        );
    }

    #[test]
    fn operand_type_mismatch() {
        only(
            "%a = \"d.c\"() : () -> i32\n\"d.u\"(%a) : (f32) -> ()",
            "E051",
        );
    }

    #[test]
    fn operand_count_mismatch() {
        only("%a = \"d.c\"() : () -> i32\n\"d.u\"(%a) : () -> ()", "E052");
    }

    #[test]
    fn result_count_mismatch() {
        only("%a, %b = \"d.c\"() : () -> i32", "E085");
    }

    #[test]
    fn unknown_block() {
        only(
            "\"d.op\"() ({ ^bb0: \"d.y\"()[^nope] : () -> () }) : () -> ()",
            "E079",
        );
    }

    #[test]
    fn duplicate_block() {
        only(
            "\"d.op\"() ({ ^bb0: \"d.y\"() : () -> () ^bb0: \"d.z\"() : () -> () }) : () -> ()",
            "E077",
        );
    }

    #[test]
    fn unknown_alias_is_not_an_alias() {
        // `!nope` with no definition is a dialect type, not an error
        dump("\"d.op\"() : () -> !nope");
    }

    #[test]
    fn integer_literal_out_of_range() {
        only("\"d.op\"() {k = 300 : i8} : () -> ()", "E089");
    }

    #[test]
    fn ops_a_dialect_does_not_convert_are_unsupported() {
        let c = run("test.func @f() { }");
        assert!(has_code(&c, "E098"), "{}", c.diagnostics);
    }

    #[test]
    fn alias_cycle() {
        let c = run("!a = tuple<!b>;\n!b = tuple<!a>;\n\"d.op\"() : () -> !a");
        assert!(c.has_error);
        assert!(has_code(&c, "E062"), "{}", c.diagnostics);
    }

    #[test]
    fn errors_do_not_hide_later_ops() {
        let c =
            run("\"d.op\"() : () -> (wat)\n%a = \"d.c\"() : () -> i32\n\"d.u\"(%a) : (f32) -> ()");
        assert!(has_code(&c, "E096"));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }
}

mod custom {
    use super::*;

    #[test]
    fn binary() {
        let t = round_trip(
            "%a = test.const 1 : i32\n%b = test.const 2 : i32\n%r = test.binary %a, %b {note = 3} : i32",
        );
        assert!(
            t.contains("%r = \"test.binary\"(%a, %b) {note = 3} : (i32, i32) -> (i32)"),
            "{t}"
        );
    }

    #[test]
    fn const_keeps_its_value_and_type() {
        let t = round_trip("%a = test.const 42 : i32");
        assert!(
            t.contains("%a = \"test.const\"() {value = 42 : i32} : () -> (i32)"),
            "{t}"
        );
    }

    #[test]
    fn cmp_yields_an_i1_and_keeps_the_predicate() {
        let t = round_trip("%a = test.const 1 : i32\n%c = test.cmp slt, %a, %a : i32");
        assert!(
            t.contains("%c = \"test.cmp\"(%a, %a) {predicate = \"slt\"} : (i32, i32) -> (i1)"),
            "{t}"
        );
    }

    #[test]
    fn load_indexes_a_memref() {
        let t = round_trip(
            "%m = \"d.alloc\"() : () -> memref<4x4xf32>\n%i = \"d.idx\"() : () -> index\n\
             %v = test.load %m[%i, %i] : memref<4x4xf32>",
        );
        assert!(t.contains("-> (f32)"), "{t}");
        assert!(t.contains("(memref<4x4xf32>, index, index)"), "{t}");
    }

    #[test]
    fn load_of_a_non_memref() {
        let c = run("%m = \"d.x\"() : () -> i32\n%v = test.load %m[] : i32");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn branches() {
        let t = round_trip(
            "\"d.region\"() ({ ^entry(%c: i1, %x: i32): test.cond_br %c, ^t(%x : i32), ^f \
             ^t(%y: i32): test.br ^f ^f: test.noop }) : () -> ()",
        );
        assert!(
            t.contains("\"test.cond_br\"(%c)[^t(%x), ^f] : (i1) -> ()"),
            "{t}"
        );
        assert!(t.contains("\"test.br\"()[^f]"), "{t}");
    }

    #[test]
    fn call_takes_operand_types_from_the_signature() {
        let t = round_trip(
            "\"d.def\"() {sym_name = \"f\"} : () -> ()\n\
             %a = test.const 1 : i32\n%r = test.call @f(%a) : (i32) -> i32",
        );
        assert!(
            t.contains("\"test.call\"(%a) {callee = @f} : (i32) -> (i32)"),
            "{t}"
        );
    }

    #[test]
    fn call_with_a_wrong_operand_type() {
        let c = run("\"d.def\"() {sym_name = \"f\"} : () -> ()\n\
             %a = test.const 1 : i32\n%r = test.call @f(%a) : (f32) -> i32");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn ret_and_noop() {
        let t = round_trip("%a = test.const 1 : i32\ntest.ret %a : i32\ntest.noop");
        assert!(t.contains("\"test.ret\"(%a) : (i32) -> ()"), "{t}");
        assert!(t.contains("\"test.noop\"() : () -> ()"), "{t}");
    }

    #[test]
    fn scope_with_attributes_and_a_region() {
        let t = round_trip("test.scope {k = 1} { test.noop }");
        assert!(t.contains("\"test.scope\"() ({"), "{t}");
        assert!(t.contains("{k = 1}"), "{t}");
    }

    #[test]
    fn for_defines_its_induction_variable_in_the_body() {
        let t = round_trip(
            "%lb = \"d.i\"() : () -> index\n%ub = \"d.i\"() : () -> index\n\
             test.for %i = %lb to %ub { \"d.use\"(%i) : (index) -> () }",
        );
        assert!(t.contains("^bb0(%i: index):"), "{t}");
        assert!(t.contains("\"d.use\"(%i) : (index) -> ()"), "{t}");
    }

    #[test]
    fn for_with_a_step() {
        let t = round_trip(
            "%a = \"d.i\"() : () -> index\ntest.for %i = %a to %a step %a { test.noop }",
        );
        assert!(t.contains("\"test.for\"(%a, %a, %a)"), "{t}");
    }

    #[test]
    fn induction_variable_is_not_visible_outside() {
        let c = run(
            "%a = \"d.i\"() : () -> index\ntest.for %i = %a to %a { test.noop }\n\"d.use\"(%i) : (index) -> ()",
        );
        assert!(has_code(&c, "E054"), "{}", c.diagnostics);
    }

    #[test]
    fn results_are_not_visible_inside_the_op_s_own_region() {
        let c = run("%r = test.scope { \"d.use\"(%r) : (i32) -> () }");
        assert!(c.has_error, "{}", c.diagnostics);
    }

    #[test]
    fn module_through_the_builtin_dialect() {
        let t = round_trip("module @m { %a = test.const 1 : i32 }");
        assert!(t.starts_with("module @m {"), "{t}");
        assert!(t.contains("\"test.const\"()"), "{t}");
    }

    #[test]
    fn anonymous_module() {
        let t = round_trip("module { test.noop }");
        assert!(t.starts_with("module {"), "{t}");
    }

    #[test]
    fn nested_modules() {
        let t = round_trip("module @outer { module @inner { test.noop } }");
        assert!(t.contains("module @inner {"), "{t}");
    }

    #[test]
    fn custom_and_generic_forms_meet() {
        // the same op written both ways converts to the same IR
        let custom = dump("%a = test.const 7 : i32");
        let generic = dump("%a = \"test.const\"() {value = 7 : i32} : () -> (i32)");
        assert_eq!(custom, generic);
    }

    #[test]
    fn result_arity_is_checked_against_the_dialect() {
        let c = run("%a, %b = test.const 1 : i32");
        assert!(has_code(&c, "E085"), "{}", c.diagnostics);
    }

    #[test]
    fn location_after_custom_syntax() {
        let t = round_trip("test.noop loc(\"f\":1:2)");
        assert!(t.contains("loc(\"f\":1:2)"), "{t}");
    }
}

mod symbols {
    use super::*;

    const DEF_F: &str = "\"d.def\"() {sym_name = \"f\"} : () -> ()\n";

    fn uses(path: &str) -> String {
        format!("\"d.use\"() {{k = {path}}} : () -> ()")
    }

    #[test]
    fn a_reference_finds_its_definition() {
        round_trip(&format!("{DEF_F}{}", uses("@f")));
    }

    #[test]
    fn a_reference_may_precede_the_definition() {
        round_trip(&format!("{}\n{DEF_F}", uses("@f")));
    }

    #[test]
    fn resolutions_are_recorded_for_later_passes() {
        let src = format!("{DEF_F}{}\n{}", uses("@f"), uses("@missing"));
        let c = run(&src);
        let resolved = c.module.symbols.resolved();
        assert_eq!(resolved.len(), 2);
        let (_, target) = &resolved[0];
        let op = c.module.op(target.expect("@f resolves"));
        assert!(op.defines_symbol());
        assert_eq!(c.module.get_ident(op.sym_name), "f");
        assert!(resolved[1].1.is_none());
    }

    #[test]
    fn unresolved_symbol() {
        let c = run_verified(&uses("@nope"));
        assert!(has_code(&c, "E063"), "{}", c.diagnostics);
        assert_eq!(
            c.diagnostics.matches("error[").count(),
            1,
            "{}",
            c.diagnostics
        );
        assert!(c.diagnostics.contains("@nope"), "{}", c.diagnostics);
    }

    #[test]
    fn unresolved_symbol_suggests_a_close_name() {
        let c = run_verified(&format!("{DEF_F}{}", uses("@g")));
        assert!(has_code(&c, "E063"));
        let c = run_verified(&format!(
            "\"d.def\"() {{sym_name = \"counter\"}} : () -> ()\n{}",
            uses("@countr")
        ));
        assert!(
            c.diagnostics.contains("the closest name in scope"),
            "{}",
            c.diagnostics
        );
        assert!(c.diagnostics.contains("@counter"), "{}", c.diagnostics);
    }

    #[test]
    fn duplicate_definitions_point_at_the_first() {
        let c = run(&format!("{DEF_F}{DEF_F}"));
        assert!(has_code(&c, "E064"), "{}", c.diagnostics);
        assert_eq!(
            c.diagnostics.matches("error[").count(),
            1,
            "{}",
            c.diagnostics
        );
        assert!(
            c.diagnostics.contains("first defined here"),
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn the_same_name_in_different_tables_is_fine() {
        round_trip(&format!(
            "{DEF_F}module @m {{ \"d.def\"() {{sym_name = \"f\"}} : () -> () }}"
        ));
    }

    #[test]
    fn a_module_defines_a_symbol_in_its_parent() {
        round_trip(&format!("module @m {{ test.noop }}\n{}", uses("@m")));
    }

    #[test]
    fn nested_lookup_goes_through_tables() {
        round_trip(&format!(
            "module @a {{ module @b {{ \"d.def\"() {{sym_name = \"c\"}} : () -> () }} }}\n{}",
            uses("@a::@b::@c")
        ));
    }

    #[test]
    fn lookup_only_searches_the_nearest_table() {
        // `@f` is defined outside the module, and a module does not look outward
        let c = run_verified(&format!("{DEF_F}module @m {{ {} }}", uses("@f")));
        assert!(has_code(&c, "E063"), "{}", c.diagnostics);
    }

    #[test]
    fn a_path_through_a_missing_segment() {
        let c = run_verified(&format!(
            "module @a {{ test.noop }}\n{}",
            uses("@a::@missing")
        ));
        assert!(has_code(&c, "E063"), "{}", c.diagnostics);
        assert!(c.diagnostics.contains("@a::@missing"), "{}", c.diagnostics);
    }

    #[test]
    fn a_path_through_something_that_is_not_a_table() {
        let c = run_verified(&format!("{DEF_F}{}", uses("@f::@x")));
        assert!(has_code(&c, "E063"), "{}", c.diagnostics);
        assert!(
            c.diagnostics.contains("does not contain symbols"),
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn references_inside_regions_use_the_enclosing_table() {
        round_trip(&format!(
            "module @m {{ \"d.def\"() {{sym_name = \"g\"}} : () -> () \
             \"d.op\"() ({{ \"d.use\"() {{k = @g}} : () -> () }}) : () -> () }}"
        ));
    }

    #[test]
    fn a_non_table_op_does_not_start_a_scope() {
        // the region belongs to `d.op`, not a table: `@f` is the module's
        round_trip(&format!(
            "{DEF_F}\"d.op\"() ({{ \"d.use\"() {{k = @f}} : () -> () }}) : () -> ()"
        ));
    }

    #[test]
    fn attribute_aliases_with_symbols_are_checked_at_every_use() {
        // the alias mentions @f; the use inside @m cannot see it
        let c = run_verified(&format!(
            "{DEF_F}#r = @f;\n{}\nmodule @m {{ {} }}",
            uses("#r"),
            uses("#r")
        ));
        assert!(has_code(&c, "E063"), "{}", c.diagnostics);
        assert_eq!(
            c.diagnostics.matches("error[").count(),
            1,
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn symbols_in_lists_and_dictionaries() {
        let c = run(&format!(
            "{DEF_F}\"d.op\"() {{k = [@f, {{x = @f}}]}} : () -> ()"
        ));
        assert!(!c.has_error, "{}", c.diagnostics);
        let c = run("\"d.op\"() {k = [@a, {x = @b}]}} : () -> ()");
        assert!(c.has_error);
    }

    #[test]
    fn dialects_declare_which_ops_are_tables() {
        // `builtin.module` in generic form is a table too
        let t = round_trip(
            "\"builtin.module\"() ({ \"d.def\"() {sym_name = \"x\"} : () -> () }) {sym_name = \"m\"} : () -> ()\n\
             \"d.use\"() {k = @m::@x} : () -> ()",
        );
        assert!(t.contains("module @m"), "{t}");
    }

    #[test]
    fn many_symbols_resolve_quickly() {
        let n = 20_000;
        let mut src = String::new();
        for i in 0..n {
            src.push_str(&format!("\"d.def\"() {{sym_name = \"s{i}\"}} : () -> ()\n"));
        }
        for i in 0..n {
            src.push_str(&format!(
                "\"d.use\"() {{k = @s{}}} : () -> ()\n",
                (i * 7) % n
            ));
        }
        let t = std::time::Instant::now();
        let c = run(&src);
        assert!(
            !c.has_error,
            "{}",
            &c.diagnostics[..c.diagnostics.len().min(300)]
        );
        assert!(t.elapsed().as_secs() < 20);
    }
}

mod arith {
    use super::*;

    fn rt(body: &str) -> String {
        round_trip(&format!(
            "func.func @f(%a: i32, %b: i32, %x: f32, %y: f32) {{\n{body}\n}}"
        ))
    }

    #[test]
    fn constants() {
        let t = round_trip(
            "%c = arith.constant 42 : i32\n%d = arith.constant -7 : i64\n%e = arith.constant 1.5 : f32\n\
             %f = arith.constant true\n%g = arith.constant dense<[1, 2]> : tensor<2xi32>\n\
             %h = arith.constant 3 : index",
        );
        assert!(t.contains("%c = arith.constant 42 : i32"), "{t}");
        assert!(t.contains("%f = arith.constant true"), "{t}");
        assert!(t.contains("dense<[1, 2]> : tensor<2xi32>"), "{t}");
    }

    #[test]
    fn constant_without_a_type() {
        let c = run("%c = arith.constant 42");
        assert!(has_code(&c, "E060"), "{}", c.diagnostics);
    }

    #[test]
    fn constant_out_of_range() {
        let c = run("%c = arith.constant 300 : i8");
        assert!(has_code(&c, "E089"), "{}", c.diagnostics);
    }

    #[test]
    fn constant_of_the_wrong_kind() {
        let c = run("%c = arith.constant 1.5 : i32");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
        let c = run("%c = arith.constant 1 : f32");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn integer_binary_ops() {
        for op in [
            "addi",
            "subi",
            "muli",
            "divsi",
            "divui",
            "remsi",
            "remui",
            "andi",
            "ori",
            "xori",
            "shli",
            "shrsi",
            "shrui",
            "maxsi",
            "minui",
            "ceildivsi",
            "ceildivui",
            "floordivsi",
        ] {
            let t = rt(&format!("%r = arith.{op} %a, %b : i32"));
            assert!(
                t.contains(&format!("%r = arith.{op} %a, %b : i32")),
                "{op}: {t}"
            );
        }
    }

    #[test]
    fn float_ops() {
        for op in [
            "addf", "subf", "mulf", "divf", "remf", "maximumf", "minnumf",
        ] {
            let t = rt(&format!("%r = arith.{op} %x, %y : f32"));
            assert!(
                t.contains(&format!("%r = arith.{op} %x, %y : f32")),
                "{op}: {t}"
            );
        }
        let t = rt("%r = arith.negf %x : f32");
        assert!(t.contains("%r = arith.negf %x : f32"), "{t}");
    }

    /// `body` in a function that has a float, integer and tensor of each kind to use.
    fn rt_math(body: &str) -> String {
        round_trip(&format!(
            "func.func @f(%a: f32, %b: f32, %c: f32, %x: f32, %y: f32, %n: i32, %i: i32, %j: i32, %t: tensor<4xf32>) {{\n{body}\n}}"
        ))
    }

    #[test]
    fn scaleb_takes_a_float_and_an_integer() {
        let t = rt_math("%r = arith.scaleb %x, %n : f32, i32");
        assert!(t.contains("%r = arith.scaleb %x, %n : f32, i32"), "{t}");
        let c = run("func.func @f(%x: f32, %y: f32) {\n%r = arith.scaleb %x, %y : f32, f32\n}");
        assert!(c.has_error, "the exponent is an integer: {}", c.diagnostics);
    }

    #[test]
    fn the_extended_integer_ops_give_two_results() {
        let t = rt_math("%s, %o = arith.addui_extended %i, %j : i32, i1");
        assert!(
            t.contains("%s, %o = arith.addui_extended %i, %j : i32, i1"),
            "{t}"
        );
        for op in ["mulsi_extended", "mului_extended"] {
            let t = rt_math(&format!("%l, %h = arith.{op} %i, %j : i32"));
            assert!(
                t.contains(&format!("%l, %h = arith.{op} %i, %j : i32")),
                "{op}: {t}"
            );
        }
    }

    #[test]
    fn math_functions_print_as_they_are_written() {
        for op in [
            "absf",
            "acos",
            "acosh",
            "asin",
            "asinh",
            "atan",
            "atanh",
            "cbrt",
            "ceil",
            "cos",
            "cosh",
            "erf",
            "erfc",
            "exp",
            "exp2",
            "expm1",
            "floor",
            "log",
            "log10",
            "log1p",
            "log2",
            "round",
            "roundeven",
            "rsqrt",
            "sin",
            "sinh",
            "sqrt",
            "tan",
            "tanh",
            "trunc",
        ] {
            let t = rt_math(&format!("%r = math.{op} %x : f32"));
            assert!(t.contains(&format!("%r = math.{op} %x : f32")), "{op}: {t}");
        }
        for op in ["atan2", "copysign", "powf"] {
            let t = rt_math(&format!("%r = math.{op} %x, %y : f32"));
            assert!(
                t.contains(&format!("%r = math.{op} %x, %y : f32")),
                "{op}: {t}"
            );
        }
        for op in ["absi", "ctlz", "cttz", "ctpop"] {
            let t = rt_math(&format!("%r = math.{op} %i : i32"));
            assert!(t.contains(&format!("%r = math.{op} %i : i32")), "{op}: {t}");
        }
        for op in ["isfinite", "isinf", "isnan", "isnormal"] {
            let t = rt_math(&format!("%r = math.{op} %x : f32"));
            assert!(t.contains(&format!("%r = math.{op} %x : f32")), "{op}: {t}");
        }
        assert!(
            rt_math("%r = math.fma %a, %b, %c : f32").contains("%r = math.fma %a, %b, %c : f32")
        );
        assert!(
            rt_math("%r = math.fpowi %a, %n : f32, i32")
                .contains("%r = math.fpowi %a, %n : f32, i32")
        );
        assert!(rt_math("%r = math.ipowi %i, %j : i32").contains("%r = math.ipowi %i, %j : i32"));
        assert!(
            rt_math("%r = math.exp %t : tensor<4xf32>")
                .contains("%r = math.exp %t : tensor<4xf32>")
        );
    }

    #[test]
    fn attribute_dictionary_before_the_type() {
        let t = rt("%r = arith.addf %x, %y {fast, n = 2} : f32");
        assert!(t.contains("arith.addf %x, %y {fast, n = 2} : f32"), "{t}");
    }

    #[test]
    fn comparisons_yield_i1() {
        let t = rt("%c = arith.cmpi slt, %a, %b : i32\n%d = arith.cmpf olt, %x, %y : f32");
        assert!(t.contains("%c = arith.cmpi slt, %a, %b : i32"), "{t}");
        assert!(t.contains("%d = arith.cmpf olt, %x, %y : f32"), "{t}");
        // the result really is an i1: it can be selected on
        rt("%c = arith.cmpi eq, %a, %b : i32\n%s = arith.select %c, %a, %b : i32");
    }

    #[test]
    fn every_predicate() {
        for p in [
            "eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge",
        ] {
            rt(&format!("%c = arith.cmpi {p}, %a, %b : i32"));
        }
        for p in [
            "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "une", "uno",
        ] {
            rt(&format!("%c = arith.cmpf {p}, %x, %y : f32"));
        }
    }

    #[test]
    fn unknown_predicate() {
        let c = run("func.func @f(%a: i32) {\n %c = arith.cmpi wat, %a, %a : i32\n}");
        assert!(has_code(&c, "E101"), "{}", c.diagnostics);
        assert!(c.diagnostics.contains("slt"), "{}", c.diagnostics);
    }

    #[test]
    fn a_float_predicate_on_an_integer_compare() {
        let c = run("func.func @f(%a: i32) {\n %c = arith.cmpi olt, %a, %a : i32\n}");
        assert!(has_code(&c, "E101"), "{}", c.diagnostics);
    }

    #[test]
    fn select() {
        let t = rt("%c = arith.cmpi slt, %a, %b : i32\n%s = arith.select %c, %a, %b : i32");
        assert!(t.contains("%s = arith.select %c, %a, %b : i32"), "{t}");
    }

    #[test]
    fn select_needs_an_i1_condition() {
        let c = run("func.func @f(%a: i32) {\n %s = arith.select %a, %a, %a : i32\n}");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn casts() {
        for (op, from, to) in [
            ("extsi", "i32", "i64"),
            ("extui", "i8", "i32"),
            ("trunci", "i64", "i32"),
            ("extf", "f32", "f64"),
            ("truncf", "f64", "f32"),
            ("sitofp", "i32", "f32"),
            ("uitofp", "i8", "f64"),
            ("fptosi", "f32", "i32"),
            ("fptoui", "f64", "i8"),
            ("index_cast", "index", "i32"),
            ("index_cast", "i64", "index"),
            ("bitcast", "i32", "f32"),
        ] {
            let src =
                format!("func.func @f(%v: {from}) {{\n %r = arith.{op} %v : {from} to {to}\n}}");
            let t = round_trip(&src);
            assert!(
                t.contains(&format!("%r = arith.{op} %v : {from} to {to}")),
                "{t}"
            );
        }
    }

    #[test]
    fn casts_check_widths_and_kinds() {
        for (op, from, to) in [
            ("extsi", "i64", "i32"),
            ("trunci", "i32", "i64"),
            ("extf", "f64", "f32"),
            ("sitofp", "f32", "f32"),
            ("fptosi", "i32", "i32"),
            ("index_cast", "i32", "i64"),
            ("bitcast", "i32", "f64"),
        ] {
            let c = run(&format!(
                "func.func @f(%v: {from}) {{\n %r = arith.{op} %v : {from} to {to}\n}}"
            ));
            assert!(
                has_code(&c, "E059"),
                "{op} {from} to {to}: {}",
                c.diagnostics
            );
        }
    }

    #[test]
    fn integer_ops_reject_floats_and_back() {
        let c = run("func.func @f(%x: f32) {\n %r = arith.addi %x, %x : f32\n}");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
        let c = run("func.func @f(%a: i32) {\n %r = arith.addf %a, %a : i32\n}");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn operands_must_have_the_annotated_type() {
        let c = run("func.func @f(%a: i32, %x: f32) {\n %r = arith.addi %a, %x : i32\n}");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn operand_count() {
        let c = run("func.func @f(%a: i32) {\n %r = arith.addi %a : i32\n}");
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
        let c = run("func.func @f(%a: f32) {\n %r = arith.negf %a, %a : f32\n}");
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
    }

    #[test]
    fn shaped_operands() {
        round_trip(
            "func.func @f(%a: tensor<4xi32>, %b: tensor<4xi32>, %v: vector<4xf32>) {\n\
             %r = arith.addi %a, %b : tensor<4xi32>\n\
             %c = arith.cmpi slt, %a, %b : tensor<4xi32>\n\
             %s = arith.select %c, %a, %b : tensor<4xi32>\n\
             %n = arith.negf %v : vector<4xf32>\n}",
        );
    }

    #[test]
    fn a_comparison_of_shaped_values_is_a_shaped_i1() {
        let t = round_trip(
            "func.func @f(%v: vector<4xi32>) {\n %c = arith.cmpi eq, %v, %v : vector<4xi32>\n\
             %s = arith.select %c, %v, %v : vector<4xi32>\n}",
        );
        assert!(t.contains("arith.select %c, %v, %v : vector<4xi32>"), "{t}");
    }

    #[test]
    fn custom_and_generic_forms_agree() {
        let custom = dump("func.func @f(%a: i32) {\n %r = arith.addi %a, %a : i32\n}");
        let generic =
            dump("func.func @f(%a: i32) {\n %r = \"arith.addi\"(%a, %a) : (i32, i32) -> i32\n}");
        assert_eq!(custom, generic);
    }

    #[test]
    fn an_op_the_dialect_does_not_have() {
        let c = run("%r = arith.frobnicate %a : i32");
        assert!(c.has_error);
    }

    #[test]
    fn flags_come_from_the_dialect() {
        let c = run(
            "%c = arith.constant 1 : i32\n%d = arith.addi %c, %c : i32\n%e = arith.divsi %c, %c : i32",
        );
        let ops: Vec<_> = c.module.body_ops(c.module.root).collect();
        let flags = |i: usize| c.module.op(ops[i]).flags;
        use crate::parser::ir::flags::OpFlags;
        assert!(flags(0).contains(OpFlags::PURE | OpFlags::IS_CONST));
        assert!(flags(1).contains(OpFlags::PURE | OpFlags::COMMUTATIVE));
        // a division may trap, so it is not pure
        assert!(!flags(2).contains(OpFlags::PURE));
        assert!(flags(2).contains(OpFlags::MAY_TRAP));
    }
}

mod func {
    use super::*;

    const ADD: &str = "func.func @add(%a: i32, %b: i32) -> i32 {\n\
        %r = arith.addi %a, %b : i32\n func.return %r : i32\n}\n";

    #[test]
    fn a_definition() {
        let t = round_trip(ADD);
        assert!(
            t.starts_with("func.func @add(%a: i32, %b: i32) -> i32 {"),
            "{t}"
        );
        assert!(t.contains("  func.return %r : i32"), "{t}");
    }

    #[test]
    fn a_declaration() {
        let t = round_trip("func.func private @ext(i32, f32) -> (i32, f32)");
        assert!(
            t.contains("func.func private @ext(i32, f32) -> (i32, f32)"),
            "{t}"
        );
    }

    #[test]
    fn no_parameters_no_results() {
        let t = round_trip("func.func @main() {\n func.return\n}");
        assert!(t.contains("func.func @main() {"), "{t}");
        assert!(t.contains("  func.return\n"), "{t}");
    }

    #[test]
    fn several_results() {
        let t = round_trip(
            "func.func @pair(%a: i32, %b: f32) -> (i32, f32) {\n func.return %a, %b : i32, f32\n}",
        );
        assert!(t.contains("-> (i32, f32)"), "{t}");
    }

    #[test]
    fn a_function_typed_result_is_parenthesised() {
        round_trip("func.func private @mk() -> ((i32) -> i32)");
    }

    #[test]
    fn visibility() {
        for v in ["private", "nested"] {
            let t = round_trip(&format!("func.func {v} @f()"));
            assert!(t.contains(&format!("func.func {v} @f()")), "{t}");
        }
        let t = round_trip("func.func public @f()");
        assert!(t.contains("func.func @f()"), "public is the default: {t}");
    }

    #[test]
    fn extra_attributes() {
        let t = round_trip("func.func @f() attributes {inline, level = 2} {\n func.return\n}");
        assert!(t.contains("attributes {inline, level = 2}"), "{t}");
    }

    #[test]
    fn call_a_function() {
        let t = round_trip(&format!(
            "{ADD}func.func @main(%x: i32) -> i32 {{\n\
             %r = func.call @add(%x, %x) : (i32, i32) -> i32\n func.return %r : i32\n}}"
        ));
        assert!(
            t.contains("%r = func.call @add(%x, %x) : (i32, i32) -> (i32)"),
            "{t}"
        );
    }

    #[test]
    fn call_before_the_definition() {
        round_trip(&format!(
            "func.func @main(%x: i32) {{\n %r = func.call @add(%x, %x) : (i32, i32) -> i32\n func.return\n}}\n{ADD}"
        ));
    }

    #[test]
    fn recursion() {
        round_trip(
            "func.func @loop(%x: i32) -> i32 {\n %r = func.call @loop(%x) : (i32) -> i32\n func.return %r : i32\n}",
        );
    }

    #[test]
    fn call_a_declaration() {
        round_trip(
            "func.func private @ext(i32) -> i32\nfunc.func @f(%x: i32) {\n %r = func.call @ext(%x) : (i32) -> i32\n func.return\n}",
        );
    }

    #[test]
    fn calling_nothing() {
        let c = run_verified(
            "func.func @f(%x: i32) {\n %r = func.call @nope(%x) : (i32) -> i32\n func.return\n}",
        );
        assert!(has_code(&c, "E063"), "{}", c.diagnostics);
        assert_eq!(
            c.diagnostics.matches("error[").count(),
            1,
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn a_misspelled_callee_gets_a_suggestion() {
        let c = run_verified(&format!(
            "{ADD}func.func @main(%x: i32) {{\n %r = func.call @ad(%x, %x) : (i32, i32) -> i32\n func.return\n}}"
        ));
        assert!(c.diagnostics.contains("@add"), "{}", c.diagnostics);
        assert!(
            c.diagnostics.contains("the closest name in scope"),
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn two_functions_with_one_name() {
        let c = run("func.func @f()\nfunc.func @f()");
        assert!(has_code(&c, "E064"), "{}", c.diagnostics);
        assert!(
            c.diagnostics.contains("first defined here"),
            "{}",
            c.diagnostics
        );
        assert_eq!(
            c.diagnostics.matches("error[").count(),
            1,
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn functions_are_resolvable_through_modules() {
        round_trip(
            "module @lib { func.func @helper() { func.return } }\n\
             func.func @main() {\n func.call @lib::@helper() : () -> ()\n func.return\n}",
        );
    }

    #[test]
    fn call_arity_and_types() {
        let c = run(&format!(
            "{ADD}func.func @m(%x: i32) {{\n %r = func.call @add(%x) : (i32, i32) -> i32\n func.return\n}}"
        ));
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
        let c = run(&format!(
            "{ADD}func.func @m(%x: f32) {{\n %r = func.call @add(%x, %x) : (i32, i32) -> i32\n func.return\n}}"
        ));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn call_result_count() {
        let c = run(
            "func.func private @f() -> (i32, i32)\nfunc.func @m() {\n %r = func.call @f() : () -> (i32, i32)\n func.return\n}",
        );
        assert!(has_code(&c, "E085"), "{}", c.diagnostics);
    }

    #[test]
    fn return_is_checked_against_the_function() {
        let c = run("func.func @f(%a: i32) -> i32 {\n func.return\n}");
        assert!(has_code(&c, "E058"), "{}", c.diagnostics);
        let c = run("func.func @f(%a: i32) -> i32 {\n func.return %a, %a : i32, i32\n}");
        assert!(has_code(&c, "E058"), "{}", c.diagnostics);
        let c = run("func.func @f(%a: i32) -> f32 {\n func.return %a : i32\n}");
        assert!(
            has_code(&c, "E051") || has_code(&c, "E057"),
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn return_type_annotation_must_match() {
        let c = run("func.func @f(%a: i32) -> i32 {\n func.return %a : f32\n}");
        assert!(c.has_error, "{}", c.diagnostics);
    }

    #[test]
    fn a_function_cannot_see_outer_values() {
        let c = run(
            "%v = arith.constant 1 : i32\nfunc.func @f() {\n %r = arith.addi %v, %v : i32\n func.return\n}",
        );
        assert!(has_code(&c, "E054"), "{}", c.diagnostics);
    }

    #[test]
    fn parameters_are_scoped_to_their_function() {
        let c = run(
            "func.func @f(%a: i32) {\n func.return\n}\nfunc.func @g() {\n %r = arith.addi %a, %a : i32\n func.return\n}",
        );
        assert!(has_code(&c, "E054"), "{}", c.diagnostics);
    }

    #[test]
    fn duplicate_parameter_names() {
        let c = run("func.func @f(%a: i32, %a: i32) {\n func.return\n}");
        assert!(has_code(&c, "E053"), "{}", c.diagnostics);
    }

    #[test]
    fn a_definition_needs_named_parameters() {
        let c = run("func.func @f(i32) {\n func.return\n}");
        assert!(c.has_error, "{}", c.diagnostics);
    }

    #[test]
    fn several_blocks() {
        let t = round_trip(
            "func.func @f(%a: i32, %c: i1) {\n test.cond_br %c, ^t(%a : i32), ^f\n\
             ^t(%x: i32):\n func.return\n ^f:\n func.return\n}",
        );
        assert!(t.contains("^t(%x: i32):"), "{t}");
        assert!(t.contains("^f:"), "{t}");
    }

    #[test]
    fn the_generic_form_is_the_same_function() {
        let custom = dump(ADD);
        let generic = dump(
            "\"func.func\"() ({\n ^bb0(%a: i32, %b: i32):\n %r = \"arith.addi\"(%a, %b) : (i32, i32) -> i32\n\
             \"func.return\"(%r) : (i32) -> ()\n}) {sym_name = \"add\", function_type = (i32, i32) -> i32} : () -> ()",
        );
        assert_eq!(custom, generic);
    }

    #[test]
    fn a_function_symbol_is_found_by_the_generic_form_too() {
        round_trip(
            "\"func.func\"() ({\n ^bb0:\n \"func.return\"() : () -> ()\n}) {sym_name = \"g\", function_type = () -> ()} : () -> ()\n\
             func.func @h() {\n func.call @g() : () -> ()\n func.return\n}",
        );
    }

    #[test]
    fn flags_come_from_the_dialect() {
        use crate::parser::ir::flags::OpFlags;
        let c = run("func.func @f() {\n func.return\n}");
        let f = c.module.body_ops(c.module.root).next().unwrap();
        let flags = c.module.op(f).flags;
        assert!(flags.contains(OpFlags::SYMBOL | OpFlags::ISOLATED_FROM_ABOVE));
        assert!(!flags.contains(OpFlags::SYMBOL_TABLE));
        let ret = c.module.body_ops(f).next().unwrap();
        assert!(
            c.module
                .op(ret)
                .flags
                .contains(OpFlags::TERMINATOR | OpFlags::RETURN)
        );
    }

    #[test]
    fn a_program() {
        let t = round_trip(
            "func.func @fact(%n: i32) -> i32 {\n\
             %one = arith.constant 1 : i32\n\
             %c = arith.cmpi sle, %n, %one : i32\n\
             %m = arith.subi %n, %one : i32\n\
             %r = func.call @fact(%m) : (i32) -> i32\n\
             %p = arith.muli %n, %r : i32\n\
             %s = arith.select %c, %one, %p : i32\n\
             func.return %s : i32\n}\n\
             func.func @main() -> i32 {\n\
             %ten = arith.constant 10 : i32\n\
             %r = func.call @fact(%ten) : (i32) -> i32\n\
             func.return %r : i32\n}",
        );
        assert!(t.contains("func.func @fact(%n: i32) -> i32 {"), "{t}");
    }
}

mod generics {
    use super::*;

    const ID: &str = "func.func @id(%a: !gen.t<0: integer>) -> !gen.t<0: integer> {\n func.return %a : !gen.t<0: integer>\n}\n";

    #[test]
    fn a_generic_function_round_trips_by_parameter_name() {
        let t = round_trip(ID);
        assert!(
            t.starts_with("func.func @id(%a: !gen.t<0: integer>) -> !gen.t<0: integer> {"),
            "{t}"
        );
        assert!(t.contains("func.return %a : !gen.t<0: integer>"), "{t}");
    }

    #[test]
    fn several_parameters_and_constraints() {
        let t = round_trip(
            "func.func @f(%a: !gen.t<0>, %b: !gen.t<1: number>, %c: !gen.t<2: float>, %d: memref<#gen.v<3>xi8>) {\n func.return\n}",
        );
        assert!(
            t.contains("(%a: !gen.t<0>, %b: !gen.t<1: number>, %c: !gen.t<2: float>, %d: memref<#gen.v<3>xi8>)"),
            "{t}"
        );
    }

    #[test]
    fn the_body_is_checked_through_the_constraint() {
        // a body works on T with `gen` ops, which its bound gives
        round_trip(
            "func.func @double(%a: !gen.t<0: integer>) -> !gen.t<0: integer> {\n %r = gen.add %a, %a : !gen.t<0: integer>\n func.return %r : !gen.t<0: integer>\n}",
        );
        round_trip(
            "func.func @half(%a: !gen.t<0: float>) -> !gen.t<0: float> {\n %r = gen.div %a, %a : !gen.t<0: float>\n func.return %r : !gen.t<0: float>\n}",
        );
    }

    #[test]
    fn the_constraint_forbids_the_wrong_operations() {
        let c = run(
            "func.func @f(%a: !gen.t<0: float>) -> !gen.t<0: float> {\n %r = arith.addi %a, %a : !gen.t<0: float>\n func.return %r : !gen.t<0: float>\n}",
        );
        assert!(has_code(&c, "E244"), "{}", c.diagnostics);
        // a concrete op on a parameter is refused whatever the bound: it is a `gen` op's job
        for t in ["!gen.t<0: integer>", "!gen.t<0: type>", "!gen.t<0>"] {
            let c = run(&format!(
                "func.func @f(%a: {t}) -> {t} {{\n %r = arith.addi %a, %a : {t}\n func.return %r : {t}\n}}"
            ));
            assert!(has_code(&c, "E244"), "{t}: {}", c.diagnostics);
        }
    }

    #[test]
    fn a_parameter_outside_its_function_is_an_unknown_type() {
        let c = run("func.func @f(%a: T) {\n func.return\n}");
        assert!(has_code(&c, "E096"), "{}", c.diagnostics);
        let c = run(&format!("{ID}func.func @g(%a: T) {{\n func.return\n}}"));
        assert!(has_code(&c, "E096"), "{}", c.diagnostics);
    }

    #[test]
    fn functions_may_reuse_a_parameter_name() {
        round_trip(&format!(
            "{ID}func.func @other(%a: !gen.t<0: float>) -> !gen.t<0: float> {{\n func.return %a : !gen.t<0: float>\n}}"
        ));
    }

    #[test]
    fn an_unknown_constraint() {
        let c = run("func.func @f(%a: !gen.t<0: wat>) {\n func.return\n}");
        assert!(has_code(&c, "E096"), "{}", c.diagnostics);
    }

    #[test]
    fn constant_parameters_in_shapes() {
        let t = round_trip(
            "func.func @f(%a: tensor<#gen.v<1>x!gen.t<0>>, %b: vector<#gen.v<1>x!gen.t<0>>) -> tensor<#gen.v<1>x!gen.t<0>> {\n\
             func.return %a : tensor<#gen.v<1>x!gen.t<0>>\n}",
        );
        assert!(t.contains("tensor<#gen.v<1>x!gen.t<0>>"), "{t}");
        assert!(t.contains("vector<#gen.v<1>x!gen.t<0>>"), "{t}");
        round_trip(
            "func.func @g(%a: tensor<4x!gen.t<0>>, %b: tensor<#gen.v<1>x4x!gen.t<0>>, %c: tensor<?x!gen.t<0>>) {\n func.return\n}",
        );
    }

    // MARK: Calls

    #[test]
    fn explicit_arguments() {
        let t = round_trip(&format!(
            "{ID}func.func @m(%x: i32) -> i32 {{\n %r = func.call @id<i32>(%x) : (i32) -> i32\n func.return %r : i32\n}}"
        ));
        assert!(t.contains("func.call @id<i32>(%x)"), "{t}");
    }

    #[test]
    fn arguments_are_inferred_from_the_call() {
        let t = round_trip(&format!(
            "{ID}func.func @m(%x: i64) -> i64 {{\n %r = func.call @id(%x) : (i64) -> i64\n func.return %r : i64\n}}"
        ));
        assert!(t.contains("func.call @id(%x)"), "{t}");
    }

    #[test]
    fn shapes_are_inferred_too() {
        round_trip(
            "func.func @fill(%a: tensor<#gen.v<1>x!gen.t<0>>) -> tensor<#gen.v<1>x!gen.t<0>> {\n func.return %a : tensor<#gen.v<1>x!gen.t<0>>\n}\n\
             func.func @m(%x: tensor<16xf32>) -> tensor<16xf32> {\n\
             %r = func.call @fill(%x) : (tensor<16xf32>) -> tensor<16xf32>\n func.return %r : tensor<16xf32>\n}",
        );
    }

    #[test]
    fn constant_arguments_may_be_given() {
        round_trip(
            "func.func @fill(%a: tensor<#gen.v<1>x!gen.t<0>>) -> tensor<#gen.v<1>x!gen.t<0>> {\n func.return %a : tensor<#gen.v<1>x!gen.t<0>>\n}\n\
             func.func @m(%x: tensor<16xf32>) -> tensor<16xf32> {\n\
             %r = func.call @fill<f32, 16>(%x) : (tensor<16xf32>) -> tensor<16xf32>\n func.return %r : tensor<16xf32>\n}",
        );
    }

    #[test]
    fn a_wrong_constant_argument() {
        let c = run(
            "func.func @fill(%a: tensor<#gen.v<1>x!gen.t<0>>) {\n func.return\n}\n\
             func.func @m(%x: tensor<16xf32>) {\n func.call @fill<f32, 8>(%x) : (tensor<16xf32>) -> ()\n func.return\n}",
        );
        assert!(has_code(&c, "E066"), "{}", c.diagnostics);
    }

    #[test]
    fn the_wrong_number_of_arguments() {
        let c = run(&format!(
            "{ID}func.func @m(%x: i32) {{\n %r = func.call @id<i32, i64>(%x) : (i32) -> i32\n func.return\n}}"
        ));
        assert!(has_code(&c, "E102"), "{}", c.diagnostics);
        let c = run(
            "func.func @plain(%x: i32) {\n func.return\n}\nfunc.func @m(%x: i32) {\n func.call @plain<i32>(%x) : (i32) -> ()\n func.return\n}",
        );
        assert!(has_code(&c, "E102"), "{}", c.diagnostics);
    }

    #[test]
    fn a_type_that_breaks_the_constraint() {
        let c = run(&format!(
            "{ID}func.func @m(%x: f32) {{\n %r = func.call @id<f32>(%x) : (f32) -> f32\n func.return\n}}"
        ));
        assert!(has_code(&c, "E103"), "{}", c.diagnostics);
        assert!(c.diagnostics.contains("integer"), "{}", c.diagnostics);
        // also when inferred
        let c = run(&format!(
            "{ID}func.func @m(%x: f32) {{\n %r = func.call @id(%x) : (f32) -> f32\n func.return\n}}"
        ));
        assert!(has_code(&c, "E103"), "{}", c.diagnostics);
    }

    #[test]
    fn the_call_must_match_the_instantiated_signature() {
        let c = run(&format!(
            "{ID}func.func @m(%x: i32) {{\n %r = func.call @id<i32>(%x) : (i32) -> i64\n func.return\n}}"
        ));
        assert!(has_code(&c, "E066"), "{}", c.diagnostics);
        // T cannot be two types
        let c = run(
            "func.func @same(%a: !gen.t<0>, %b: !gen.t<0>) {\n func.return\n}\n\
             func.func @m(%x: i32, %y: f32) {\n func.call @same(%x, %y) : (i32, f32) -> ()\n func.return\n}",
        );
        assert!(has_code(&c, "E066"), "{}", c.diagnostics);
    }

    #[test]
    fn a_parameter_that_cannot_be_inferred() {
        // the signature uses position 1 only, so nothing at a call says what position 0 is
        let c = run(
            "func.func @zero(%a: !gen.t<1>) -> i32 {\n %z = arith.constant 0 : i32\n func.return %z : i32\n}\n\
             func.func @m(%x: f32) {\n %r = func.call @zero(%x) : (f32) -> i32\n func.return\n}",
        );
        assert!(has_code(&c, "E060"), "{}", c.diagnostics);
        // giving it makes it fine
        round_trip(
            "func.func @zero(%a: !gen.t<1>) -> i32 {\n %z = arith.constant 0 : i32\n func.return %z : i32\n}\n\
             func.func @m(%x: f32) {\n %r = func.call @zero<i8, f32>(%x) : (f32) -> i32\n func.return\n}",
        );
    }

    #[test]
    fn a_generic_function_calls_another_with_its_own_parameter() {
        round_trip(&format!(
            "{ID}func.func @outer(%a: !gen.t<0: integer>) -> !gen.t<0: integer> {{\n %r = func.call @id<!gen.t<0: integer>>(%a) : (!gen.t<0: integer>) -> !gen.t<0: integer>\n func.return %r : !gen.t<0: integer>\n}}"
        ));
        // `U: float` does not satisfy `integer`
        let c = run(&format!(
            "{ID}func.func @outer(%a: !gen.t<0: float>) -> !gen.t<0: float> {{\n %r = func.call @id<!gen.t<0: float>>(%a) : (!gen.t<0: float>) -> !gen.t<0: float>\n func.return %r : !gen.t<0: float>\n}}"
        ));
        assert!(has_code(&c, "E103"), "{}", c.diagnostics);
        // `integer` is a `number`
        round_trip(
            "func.func @num(%a: !gen.t<0: number>) -> !gen.t<0: number> {\n func.return %a : !gen.t<0: number>\n}\n\
             func.func @outer(%a: !gen.t<0: integer>) -> !gen.t<0: integer> {\n %r = func.call @num(%a) : (!gen.t<0: integer>) -> !gen.t<0: integer>\n func.return %r : !gen.t<0: integer>\n}",
        );
    }

    #[test]
    fn generic_recursion() {
        round_trip(
            "func.func @rec(%a: !gen.t<0: integer>) -> !gen.t<0: integer> {\n %r = func.call @rec<!gen.t<0: integer>>(%a) : (!gen.t<0: integer>) -> !gen.t<0: integer>\n func.return %r : !gen.t<0: integer>\n}",
        );
    }

    #[test]
    fn two_instantiations_of_one_function() {
        round_trip(&format!(
            "{ID}func.func @m(%x: i32, %y: i64) {{\n\
             %a = func.call @id(%x) : (i32) -> i32\n %b = func.call @id(%y) : (i64) -> i64\n func.return\n}}"
        ));
    }

    // MARK: Ordinary calls are checked now too

    #[test]
    fn plain_calls_are_checked_against_the_callee() {
        let c = run("func.func @f(%a: i32) -> i32 {\n func.return %a : i32\n}\n\
             func.func @m(%x: i64) {\n %r = func.call @f(%x) : (i64) -> i32\n func.return\n}");
        assert!(has_code(&c, "E066"), "{}", c.diagnostics);
        let c = run("func.func @f(%a: i32) -> i32 {\n func.return %a : i32\n}\n\
             func.func @m(%x: i32, %y: i32) {\n %r = func.call @f(%x, %y) : (i32, i32) -> i32\n func.return\n}");
        assert!(has_code(&c, "E065"), "{}", c.diagnostics);
        let c = run("func.func @f(%a: i32) -> i32 {\n func.return %a : i32\n}\n\
             func.func @m(%x: i32) {\n %r = func.call @f(%x) : (i32) -> f32\n func.return\n}");
        assert!(has_code(&c, "E066"), "{}", c.diagnostics);
    }

    #[test]
    fn a_declaration_is_a_callee_too() {
        let c = run("func.func private @ext(i32) -> i32\n\
             func.func @m(%x: f32) {\n %r = func.call @ext(%x) : (f32) -> i32\n func.return\n}");
        assert!(has_code(&c, "E066"), "{}", c.diagnostics);
    }

    #[test]
    fn dialects_without_calls_are_not_asked() {
        // `finish` runs only for dialects that converted something
        round_trip("%c = arith.constant 1 : i32");
    }
}

mod cf {
    use super::*;

    fn func(body: &str) -> String {
        format!("func.func @f(%a: i32, %c: i1) {{\n{body}\n}}")
    }

    #[test]
    fn unconditional_branch() {
        let t = round_trip(&func(
            " cf.br ^next(%a : i32)\n^next(%x: i32):\n func.return",
        ));
        assert!(t.contains("cf.br ^next(%a : i32)"), "{t}");
        assert!(t.contains("^next(%x: i32):"), "{t}");
    }

    #[test]
    fn a_branch_without_arguments() {
        round_trip(&func(" cf.br ^end\n^end:\n func.return"));
    }

    #[test]
    fn conditional_branch() {
        let t = round_trip(&func(
            " cf.cond_br %c, ^t(%a : i32), ^f\n^t(%x: i32):\n func.return\n^f:\n func.return",
        ));
        assert!(t.contains("cf.cond_br %c, ^t(%a : i32), ^f"), "{t}");
    }

    #[test]
    fn the_condition_must_be_an_i1() {
        let c = run(&func(
            " cf.cond_br %a, ^t, ^f\n^t:\n func.return\n^f:\n func.return",
        ));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn a_loop() {
        round_trip(
            "func.func @count(%n: i32) {\n %zero = arith.constant 0 : i32\n cf.br ^head(%zero : i32)\n\
             ^head(%i: i32):\n %done = arith.cmpi sge, %i, %n : i32\n cf.cond_br %done, ^exit, ^body\n\
             ^body:\n %one = arith.constant 1 : i32\n %next = arith.addi %i, %one : i32\n cf.br ^head(%next : i32)\n\
             ^exit:\n func.return\n}",
        );
    }

    #[test]
    fn branch_argument_count_is_checked() {
        let c = run(&func(" cf.br ^next\n^next(%x: i32):\n func.return"));
        assert!(has_code(&c, "E068"), "{}", c.diagnostics);
        let c = run(&func(
            " cf.br ^next(%a, %a : i32, i32)\n^next(%x: i32):\n func.return",
        ));
        assert!(has_code(&c, "E068"), "{}", c.diagnostics);
    }

    #[test]
    fn branch_argument_types_are_checked() {
        let c = run(
            "func.func @f(%f: f32) {\n cf.br ^next(%f : f32)\n^next(%x: i32):\n func.return\n}",
        );
        assert!(has_code(&c, "E069"), "{}", c.diagnostics);
        assert_eq!(
            c.diagnostics.matches("error[").count(),
            1,
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn omitted_argument_types_come_from_the_block() {
        // `%later` is used before it is defined: the target's argument type types it
        round_trip(
            "func.func @f() {\n cf.br ^next(%later)\n^next(%x: i32):\n %later = arith.constant 1 : i32\n func.return\n}",
        );
    }

    #[test]
    fn unknown_target() {
        let c = run(&func(" cf.br ^nowhere"));
        assert!(has_code(&c, "E079"), "{}", c.diagnostics);
    }

    #[test]
    fn switch() {
        let t = round_trip(
            "func.func @f(%flag: i32, %a: i32) {\n\
             cf.switch %flag : i32, [default: ^other(%a : i32), 0: ^zero, 7: ^seven(%a : i32)]\n\
             ^other(%x: i32):\n func.return\n^zero:\n func.return\n^seven(%y: i32):\n func.return\n}",
        );
        assert!(
            t.contains(
                "cf.switch %flag : i32, [default: ^other(%a : i32), 0: ^zero, 7: ^seven(%a : i32)]"
            ),
            "{t}"
        );
    }

    #[test]
    fn switch_default_may_come_anywhere() {
        let a = dump(
            "func.func @f(%flag: i32) {\n cf.switch %flag : i32, [1: ^a, default: ^d]\n^a:\n func.return\n^d:\n func.return\n}",
        );
        let b = dump(
            "func.func @f(%flag: i32) {\n cf.switch %flag : i32, [default: ^d, 1: ^a]\n^a:\n func.return\n^d:\n func.return\n}",
        );
        assert_eq!(a, b);
    }

    #[test]
    fn switch_needs_a_default() {
        let c = run(
            "func.func @f(%flag: i32) {\n cf.switch %flag : i32, [1: ^a]\n^a:\n func.return\n}",
        );
        assert!(c.has_error, "{}", c.diagnostics);
    }

    #[test]
    fn switch_flag_must_be_an_integer() {
        let c = run(
            "func.func @f(%flag: f32) {\n cf.switch %flag : f32, [default: ^a]\n^a:\n func.return\n}",
        );
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn switch_case_values_must_fit() {
        let c = run(
            "func.func @f(%flag: i8) {\n cf.switch %flag : i8, [default: ^a, 300: ^a]\n^a:\n func.return\n}",
        );
        assert!(has_code(&c, "E089"), "{}", c.diagnostics);
    }

    #[test]
    fn negative_case_values() {
        round_trip(
            "func.func @f(%flag: i32) {\n cf.switch %flag : i32, [default: ^a, -1: ^a]\n^a:\n func.return\n}",
        );
    }

    #[test]
    fn branches_are_terminators() {
        use crate::parser::ir::flags::OpFlags;
        let c = run(&func(" cf.br ^e\n^e:\n func.return"));
        let f = c.module.body_ops(c.module.root).next().unwrap();
        let entry = c.module.region(c.module.op(f).regions[0]).blocks[0];
        let br = c.module.block_ops(entry).next().unwrap();
        assert!(
            c.module
                .op(br)
                .flags
                .contains(OpFlags::TERMINATOR | OpFlags::BRANCH)
        );
    }

    #[test]
    fn the_generic_form_is_the_same_branch() {
        let custom = dump(&func(" cf.br ^e(%a : i32)\n^e(%x: i32):\n func.return"));
        let generic = dump(&func(
            " \"cf.br\"()[^e(%a)] : () -> ()\n^e(%x: i32):\n func.return",
        ));
        assert_eq!(custom, generic);
    }
}

mod scf {
    use super::*;

    fn func(body: &str) -> String {
        format!(
            "func.func @f(%c: i1, %a: i32, %b: i32, %lb: index, %ub: index, %st: index) {{\n{body}\n}}"
        )
    }

    /// A function with a buffer, bounds and values to use.
    fn work(body: &str) -> String {
        format!(
            "func.func @f(%c: i1, %x: i32, %i0: index, %n: index, %k: index, %c0: index, %c1: index, %z: f32, %m: memref<?x?xf32>) {{\n{body}\n}}"
        )
    }

    #[test]
    fn execute_region_and_index_switch_print_as_they_are_written() {
        let t = round_trip(&work(
            " %r = scf.execute_region -> i32 {\n cf.cond_br %c, ^a, ^b\n ^a:\n scf.yield %x : i32\n ^b:\n scf.yield %x : i32\n }\n \
             scf.execute_region {\n %q = arith.addi %x, %x : i32\n }",
        ));
        assert!(t.contains("%r = scf.execute_region -> (i32) {"), "{t}");
        assert!(t.contains("scf.execute_region {"), "{t}");
        let t = round_trip(&work(
            " %r = scf.index_switch %n -> i32\n case 2 {\n scf.yield %x : i32\n }\n case 5 {\n scf.yield %x : i32\n }\n default {\n scf.yield %x : i32\n }\n \
             scf.index_switch %n\n default {\n }",
        ));
        assert!(
            t.contains("%r = scf.index_switch %n -> (i32) case 2 {"),
            "{t}"
        );
        assert!(t.contains("} case 5 {") && t.contains("} default {"), "{t}");
        assert!(t.contains("scf.index_switch %n default {"), "{t}");
    }

    #[test]
    fn what_a_chosen_region_yields_is_what_the_op_gives() {
        let c = run(&work(
            " %r = scf.execute_region -> i32 {\n scf.yield %z : f32\n }",
        ));
        assert!(has_code(&c, "E088"), "{}", c.diagnostics);
        let c = run(&work(
            " %r = scf.index_switch %n -> i32\n case 1 {\n scf.yield %x : i32\n }\n default {\n scf.yield\n }",
        ));
        assert!(has_code(&c, "E087"), "{}", c.diagnostics);
        let c = run(&work(
            " scf.index_switch %n\n case 1 {\n }\n case 1 {\n }\n default {\n }",
        ));
        assert!(c.has_error, "two cases with one value: {}", c.diagnostics);
    }

    #[test]
    fn parallel_loops_forall_and_reductions_print_as_they_are_written() {
        let t = round_trip(&work(
            " scf.parallel (%i, %j) = (%c0, %c0) to (%n, %k) step (%c1, %c1) {\n %v = memref.load %m[%i, %j] : memref<?x?xf32>\n }\n \
             %s = scf.parallel (%i) = (%c0) to (%n) step (%c1) init (%z) -> (f32) {\n %v = memref.load %m[%i, %c0] : memref<?x?xf32>\n \
             scf.reduce(%v : f32) {\n ^bb0(%a: f32, %b: f32):\n %d = arith.addf %a, %b : f32\n scf.reduce.return %d : f32\n }\n }\n \
             scf.forall (%i, %j) in (%n, %k) {\n %v = memref.load %m[%i, %j] : memref<?x?xf32>\n }\n \
             scf.forall (%i) = (%c0) to (%n) step (%c1) {\n }",
        ));
        for needle in [
            "scf.parallel (%i, %j) = (%c0, %c0) to (%n, %k) step (%c1, %c1) {",
            "%s = scf.parallel (%i) = (%c0) to (%n) step (%c1) init (%z) -> (f32) {",
            "scf.reduce(%v : f32) {",
            "scf.reduce.return %d : f32",
            "scf.forall (%i, %j) in (%n, %k) {",
            "scf.forall (%i) = (%c0) to (%n) step (%c1) {",
        ] {
            assert!(t.contains(needle), "{needle}: {t}");
        }
    }

    #[test]
    fn a_parallel_loop_reduces_to_the_type_it_gives() {
        // the loop gives a float and the reduction combines an integer
        let c = run(&work(
            " %s = scf.parallel (%i) = (%c0) to (%n) step (%c1) init (%z) -> (f32) {\n \
             scf.reduce(%x : i32) {\n ^bb0(%a: i32, %b: i32):\n scf.reduce.return %a : i32\n }\n }",
        ));
        assert!(has_code(&c, "E088"), "{}", c.diagnostics);
        // a reduction gives back a value of the type it combines
        let c = run(&work(
            " %s = scf.parallel (%i) = (%c0) to (%n) step (%c1) init (%z) -> (f32) {\n \
             scf.reduce(%z : f32) {\n ^bb0(%a: f32, %b: f32):\n scf.reduce.return %x : i32\n }\n }",
        ));
        assert!(has_code(&c, "E088"), "{}", c.diagnostics);
        // one bound for each induction variable
        let c = run(&work(
            " scf.parallel (%i, %j) = (%c0) to (%n, %k) step (%c1, %c1) {\n }",
        ));
        assert!(c.has_error, "{}", c.diagnostics);
    }

    #[test]
    fn the_implicit_yield_is_in_the_ir() {
        use crate::parser::ir::flags::OpFlags;
        let t = round_trip(&func(
            " scf.for %i = %lb to %ub step %st {\n %x = arith.addi %a, %b : i32\n }",
        ));
        // the yield is implicit
        assert!(!t.contains("scf.yield"), "{t}");
        let c = run(&func(
            " scf.for %i = %lb to %ub step %st {\n %x = arith.addi %a, %b : i32\n }",
        ));
        let f = c.module.body_ops(c.module.root).next().unwrap();
        let entry = c.module.region(c.module.op(f).regions[0]).blocks[0];
        let looop = c.module.block_ops(entry).next().unwrap();
        let body = c.module.region(c.module.op(looop).regions[0]).blocks[0];
        let tail = c.module.block_tail(body);
        assert_eq!(c.module.get_string(c.module.op(tail).name), "scf.yield");
        assert!(
            c.module
                .op(tail)
                .flags
                .contains(OpFlags::TERMINATOR | OpFlags::YIELD)
        );
    }

    #[test]
    fn yield_must_match_the_results() {
        let carried = |body: &str| {
            func(&format!(
                " %r = scf.for %i = %lb to %ub step %st iter_args(%x = %a) -> (i32) {{\n {body}\n }}"
            ))
        };
        let c = run(&carried("scf.yield %lb : index"));
        assert!(has_code(&c, "E088"), "{}", c.diagnostics);
        let c = run(&carried("scf.yield %a, %b : i32, i32"));
        assert!(has_code(&c, "E087"), "{}", c.diagnostics);
        let c = run(&carried("scf.yield"));
        assert!(has_code(&c, "E087"), "{}", c.diagnostics);
    }

    #[test]
    fn a_simple_loop() {
        let t = round_trip(&func(
            " scf.for %i = %lb to %ub step %st {\n %x = arith.addi %a, %b : i32\n }",
        ));
        assert!(t.contains("scf.for %i = %lb to %ub step %st {"), "{t}");
    }

    #[test]
    fn the_induction_variable_is_in_the_body() {
        round_trip(&func(
            " scf.for %i = %lb to %ub step %st {\n %j = arith.addi %i, %i : index\n }",
        ));
    }

    #[test]
    fn a_loop_over_integers() {
        let t = round_trip(&func(
            " scf.for %i = %a to %b step %a : i32 {\n %j = arith.addi %i, %i : i32\n }",
        ));
        assert!(t.contains(" : i32 {"), "{t}");
    }

    #[test]
    fn loop_carried_values() {
        let t = round_trip(&func(
            " %sum = scf.for %i = %lb to %ub step %st iter_args(%acc = %a) -> (i32) {\n\
             %next = arith.addi %acc, %b : i32\n scf.yield %next : i32\n }\n func.return",
        ));
        assert!(t.contains("iter_args(%acc = %a) -> (i32)"), "{t}");
    }

    #[test]
    fn several_carried_values() {
        round_trip(&func(
            " %x:2 = scf.for %i = %lb to %ub step %st iter_args(%p = %a, %q = %b) -> (i32, i32) {\n\
             scf.yield %q, %p : i32, i32\n }",
        ));
    }

    #[test]
    fn loop_yield_must_match_the_carried_types() {
        let c = run(&func(
            " %s = scf.for %i = %lb to %ub step %st iter_args(%acc = %a) -> (i32) {\n scf.yield %i : index\n }",
        ));
        assert!(has_code(&c, "E088"), "{}", c.diagnostics);
        let c = run(&func(
            " %s = scf.for %i = %lb to %ub step %st iter_args(%acc = %a) -> (i32) {\n scf.yield\n }",
        ));
        assert!(has_code(&c, "E087"), "{}", c.diagnostics);
    }

    #[test]
    fn declared_result_types_must_match_the_inits() {
        let c = run(&func(
            " %s = scf.for %i = %lb to %ub step %st iter_args(%acc = %a) -> (f32) {\n scf.yield %acc : i32\n }",
        ));
        assert!(has_code(&c, "E086"), "{}", c.diagnostics);
    }

    #[test]
    fn bounds_have_the_loop_type() {
        let c = run(&func(" scf.for %i = %a to %ub step %st {\n }"));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn the_induction_variable_stays_inside() {
        let c = run(&func(
            " scf.for %i = %lb to %ub step %st {\n }\n %j = arith.addi %i, %i : index",
        ));
        assert!(has_code(&c, "E054"), "{}", c.diagnostics);
    }

    #[test]
    fn nested_loops() {
        round_trip(&func(
            " scf.for %i = %lb to %ub step %st {\n scf.for %j = %lb to %i step %st {\n %k = arith.addi %i, %j : index\n }\n }",
        ));
    }

    #[test]
    fn a_while_loop() {
        let t = round_trip(&func(
            " %r = scf.while (%x = %a) : (i32) -> (i32) {\n %go = arith.cmpi slt, %x, %b : i32\n\
             scf.condition(%go) %x : i32\n } do {\n ^bb0(%y: i32):\n %n = arith.addi %y, %y : i32\n scf.yield %n : i32\n }",
        ));
        assert!(t.contains("scf.while (%x = %a) : (i32) -> (i32) {"), "{t}");
        assert!(t.contains("scf.condition(%go) %x : i32"), "{t}");
        assert!(t.contains("} do {"), "{t}");
    }

    #[test]
    fn a_while_without_values() {
        round_trip(&func(
            " scf.while () : () -> () {\n scf.condition(%c)\n } do {\n scf.yield\n }",
        ));
    }

    #[test]
    fn while_checks_what_flows_back() {
        // the condition forwards an f32, the loop produces an i32
        let c = run(
            "func.func @f(%a: i32, %f: f32, %c: i1) {\n %r = scf.while (%x = %a) : (i32) -> (i32) {\n scf.condition(%c) %f : f32\n } do {\n ^bb0(%y: i32):\n scf.yield %y : i32\n }\n}",
        );
        assert!(has_code(&c, "E088"), "{}", c.diagnostics);
        // the after region must give back the loop's own argument types
        let c = run(
            "func.func @f(%a: i32, %c: i1, %f: f32) {\n %r = scf.while (%x = %a) : (i32) -> (f32) {\n scf.condition(%c) %f : f32\n } do {\n ^bb0(%y: f32):\n scf.yield %y : f32\n }\n}",
        );
        assert!(has_code(&c, "E088"), "{}", c.diagnostics);
    }

    #[test]
    fn the_condition_is_an_i1() {
        let c = run(
            "func.func @f(%a: i32) {\n scf.while () : () -> () {\n scf.condition(%a)\n } do {\n scf.yield\n }\n}",
        );
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn structured_and_unstructured_meet() {
        round_trip(&func(
            " scf.for %i = %lb to %ub step %st {\n cf.br ^inside\n ^inside:\n scf.yield\n }",
        ));
    }

    #[test]
    fn the_generic_form_is_the_same_op() {
        let custom = dump(&func(" scf.for %i = %lb to %ub step %st {\n }"));
        let generic = dump(&func(
            " \"scf.for\"(%lb, %ub, %st) ({\n ^bb0(%i: index):\n \"scf.yield\"() : () -> ()\n }) : (index, index, index) -> ()",
        ));
        assert_eq!(custom, generic);
    }
}

mod memref {
    use super::*;

    fn func(body: &str) -> String {
        format!("func.func @f(%i: index, %j: index, %n: index, %v: f32, %w: i32) {{\n{body}\n}}")
    }

    /// A function that has memory of several shapes to work on.
    fn memory(body: &str) -> String {
        format!(
            "func.func @f(%i: index, %n: index, %v: f32, %m: memref<?xf32>, %c: memref<2x3x4xf32>, %e: memref<6x4xf32>, %t: memref<4x8xf32>, \
             %src: memref<4x4xf32>, %shape: memref<2xindex>, %bytes: memref<2048xi8>) {{\n{body}\n}}"
        )
    }

    #[test]
    fn rank_atomics_and_realloc() {
        let t = round_trip(&memory(
            " %r = memref.rank %m : memref<?xf32>\n %o = memref.atomic_rmw addf %v, %m[%i] : (f32, memref<?xf32>) -> f32\n \
             %g = memref.realloc %m(%n) : memref<?xf32> to memref<?xf32>",
        ));
        assert!(t.contains("%r = memref.rank %m : memref<?xf32>"), "{t}");
        assert!(
            t.contains("%o = memref.atomic_rmw addf %v, %m[%i] : (f32, memref<?xf32>) -> f32"),
            "{t}"
        );
        assert!(
            t.contains("%g = memref.realloc %m(%n) : memref<?xf32> to memref<?xf32>"),
            "{t}"
        );
        let c = run(&memory(
            " %o = memref.atomic_rmw nope %v, %m[%i] : (f32, memref<?xf32>) -> f32",
        ));
        assert!(c.has_error, "an unknown kind: {}", c.diagnostics);
        let c = run(&memory(
            " %g = memref.realloc %m : memref<?xf32> to memref<?xf32>",
        ));
        assert!(
            c.has_error,
            "a size is needed for the `?`: {}",
            c.diagnostics
        );
    }

    #[test]
    fn globals() {
        let t = round_trip(
            "memref.global @table {constant} : memref<2xf32> = dense<[1.0, 2.0]> : tensor<2xf32>\nmemref.global @scratch : memref<8xi32>\n\
             func.func @f() {\n %g = memref.get_global @table : memref<2xf32>\n}",
        );
        assert!(t.contains("memref.global @table {constant} : memref<2xf32> = dense<[1.0, 2.0]> : tensor<2xf32>"), "{t}");
        assert!(t.contains("memref.global @scratch : memref<8xi32>"), "{t}");
        assert!(
            t.contains("%g = memref.get_global @table : memref<2xf32>"),
            "{t}"
        );
    }

    #[test]
    fn views_that_change_the_shape() {
        let t = round_trip(&memory(
            " %a = memref.collapse_shape %c [[0, 1], [2]] : memref<2x3x4xf32> into memref<6x4xf32>\n \
             %b = memref.expand_shape %e [[0, 1], [2]] [2, 3, 4] : memref<6x4xf32> into memref<2x3x4xf32>\n \
             %d = memref.transpose %t [1, 0] : memref<4x8xf32> to memref<8x4xf32, strided<[1, 8]>>\n \
             %r = memref.reshape %src(%shape) : (memref<4x4xf32>, memref<2xindex>) -> memref<?x?xf32>\n \
             %k = memref.reinterpret_cast %m to offset: [0], sizes: [10, %n], strides: [%n, 1] : memref<?xf32> to memref<?x?xf32, strided<[?, 1]>>\n \
             %w = memref.view %bytes[%i][%n, %n] : memref<2048xi8> to memref<?x?xf32>\n \
             %z = memref.assume_alignment %m, 16 : memref<?xf32>\n memref.prefetch %m[%i], write, locality<2>, data : memref<?xf32>",
        ));
        for needle in [
            "memref.collapse_shape %c [[0, 1], [2]] : memref<2x3x4xf32> into memref<6x4xf32>",
            "memref.expand_shape %e [[0, 1], [2]] [2, 3, 4] : memref<6x4xf32> into memref<2x3x4xf32>",
            "memref.transpose %t [1, 0] : memref<4x8xf32> to",
            "memref.reshape %src(%shape) : (memref<4x4xf32>, memref<2xindex>) -> memref<?x?xf32>",
            "memref.reinterpret_cast %m to offset: [0], sizes: [10, %n], strides: [%n, 1]",
            "memref.view %bytes[%i][%n, %n] : memref<2048xi8> to memref<?x?xf32>",
            "memref.assume_alignment %m, 16 : memref<?xf32>",
            "memref.prefetch %m[%i], write, locality<2>, data : memref<?xf32>",
        ] {
            assert!(t.contains(needle), "{needle}: {t}");
        }
    }

    #[test]
    fn dma_atomic_regions_and_metadata_print_as_written() {
        let t = round_trip(
            "func.func @f(%src: memref<64xf32>, %dst: memref<64xf32>, %tag: memref<1xi32>, %m: memref<?xf32>, %i: index, %n: index, %v: f32, %k: index) {\n \
             memref.dma_start %src[%i], %dst[%i], %n, %tag[%k] : memref<64xf32>, memref<64xf32>, memref<1xi32>\n \
             memref.dma_wait %tag[%k], %n : memref<1xi32>\n \
             %r = memref.generic_atomic_rmw %m[%i] : memref<?xf32> {\n ^bb0(%cur: f32):\n %new = arith.addf %cur, %v : f32\n memref.atomic_yield %new : f32\n }\n \
             %b, %o, %s, %t = memref.extract_strided_metadata %m : memref<?xf32>\n %p = memref.extract_aligned_pointer_as_index %m : memref<?xf32>\n}",
        );
        for needle in [
            "memref.dma_start %src[%i], %dst[%i], %n, %tag[%k] : memref<64xf32>, memref<64xf32>, memref<1xi32>",
            "memref.dma_wait %tag[%k], %n : memref<1xi32>",
            "%r = memref.generic_atomic_rmw %m[%i] : memref<?xf32> {",
            "memref.atomic_yield %new : f32",
            "%b, %o, %s, %t = memref.extract_strided_metadata %m : memref<?xf32>",
            "%p = memref.extract_aligned_pointer_as_index %m : memref<?xf32>",
        ] {
            assert!(t.contains(needle), "{needle}: {t}");
        }
        // an atomic region gives back the element it updates
        let c = run(
            "func.func @f(%m: memref<?xf32>, %i: index, %w: i32) {\n %r = memref.generic_atomic_rmw %m[%i] : memref<?xf32> {\n ^bb0(%cur: f32):\n memref.atomic_yield %w : i32\n }\n}",
        );
        assert!(c.has_error, "{}", c.diagnostics);
    }

    #[test]
    fn from_ptr_as_ptr_and_realloc_attrs_round_trip() {
        let t = round_trip(
            "func.func @f(%p: !llvm.ptr, %n: index) -> !llvm.ptr {\n \
             %m = memref.from_ptr %p, %n : memref<?xi64>\n \
             %q = memref.as_ptr %m : memref<?xi64>\n \
             %a = memref.alloc(%n) : memref<?xi64>\n \
             %r = memref.realloc %a(%n) {unchecked} : memref<?xi64> to memref<?xi64>\n \
             memref.dealloc %r {unchecked} : memref<?xi64>\n \
             func.return %q : !llvm.ptr\n}",
        );
        for needle in [
            "%m = memref.from_ptr %p, %n : memref<?xi64>",
            "%q = memref.as_ptr %m : memref<?xi64>",
            "%r = memref.realloc %a(%n) {unchecked} : memref<?xi64> to memref<?xi64>",
            "memref.dealloc %r {unchecked} : memref<?xi64>",
        ] {
            assert!(t.contains(needle), "{needle}: {t}");
        }
        // `from_ptr` requires a 1D memref result type and `as_ptr` requires a memref operand.
        let bad_rank = run("func.func @f(%p: !llvm.ptr, %n: index) {\n %m = memref.from_ptr %p, %n : memref<?x4xi64>\n}");
        assert!(bad_rank.has_error, "{}", bad_rank.diagnostics);
        let bad_as_ptr = run("func.func @f(%x: i64) -> !llvm.ptr {\n %p = memref.as_ptr %x : i64\n func.return %p : !llvm.ptr\n}");
        assert!(bad_as_ptr.has_error, "{}", bad_as_ptr.diagnostics);
    }

    #[test]
    fn reshapes_must_regroup_the_dimensions_as_written() {
        // the groups do not multiply out
        let c = run(&memory(
            " %a = memref.collapse_shape %c [[0, 1], [2]] : memref<2x3x4xf32> into memref<5x4xf32>",
        ));
        assert!(c.has_error, "{}", c.diagnostics);
        // a dimension is left out
        let c = run(&memory(
            " %a = memref.collapse_shape %c [[0], [2]] : memref<2x3x4xf32> into memref<2x4xf32>",
        ));
        assert!(c.has_error, "{}", c.diagnostics);
        // not a permutation
        let c = run(&memory(
            " %d = memref.transpose %t [0, 0] : memref<4x8xf32> to memref<4x8xf32, strided<[8, 1]>>",
        ));
        assert!(c.has_error, "{}", c.diagnostics);
    }

    #[test]
    fn allocation() {
        let t = round_trip(&func(
            " %a = memref.alloc() : memref<4x4xf32>\n %b = memref.alloc(%n) : memref<?x4xf32>\n %c = memref.alloca() : memref<8xi32>",
        ));
        assert!(t.contains("%a = memref.alloc() : memref<4x4xf32>"), "{t}");
        assert!(t.contains("%b = memref.alloc(%n) : memref<?x4xf32>"), "{t}");
        assert!(t.contains("%c = memref.alloca() : memref<8xi32>"), "{t}");
    }

    #[test]
    fn one_size_per_dynamic_dimension() {
        let c = run(&func(" %b = memref.alloc() : memref<?x4xf32>"));
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
        let c = run(&func(" %b = memref.alloc(%n) : memref<4xf32>"));
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
        let c = run(&func(" %b = memref.alloc(%v) : memref<?xf32>"));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn load_and_store() {
        let t = round_trip(&func(
            " %m = memref.alloc() : memref<4x4xf32>\n %x = memref.load %m[%i, %j] : memref<4x4xf32>\n\
             memref.store %x, %m[%j, %i] : memref<4x4xf32>\n memref.dealloc %m : memref<4x4xf32>",
        ));
        assert!(
            t.contains("%x = memref.load %m[%i, %j] : memref<4x4xf32>"),
            "{t}"
        );
        assert!(
            t.contains("memref.store %x, %m[%j, %i] : memref<4x4xf32>"),
            "{t}"
        );
        assert!(t.contains("memref.dealloc %m : memref<4x4xf32>"), "{t}");
    }

    #[test]
    fn a_scalar_memref_has_no_indices() {
        round_trip(&func(
            " %m = memref.alloc() : memref<f32>\n %x = memref.load %m[] : memref<f32>\n memref.store %x, %m[] : memref<f32>",
        ));
    }

    #[test]
    fn index_count_is_the_rank() {
        let c = run(&func(
            " %m = memref.alloc() : memref<4x4xf32>\n %x = memref.load %m[%i] : memref<4x4xf32>",
        ));
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
        let c = run(&func(
            " %m = memref.alloc() : memref<4xf32>\n memref.store %v, %m[%i, %j] : memref<4xf32>",
        ));
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
    }

    #[test]
    fn indices_are_of_type_index() {
        let c = run(&func(
            " %m = memref.alloc() : memref<4xf32>\n %x = memref.load %m[%w] : memref<4xf32>",
        ));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn stored_values_have_the_element_type() {
        let c = run(&func(
            " %m = memref.alloc() : memref<4xf32>\n memref.store %w, %m[%i] : memref<4xf32>",
        ));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn load_yields_the_element_type() {
        // `%x` is an f32: it can be stored back, and added as one
        round_trip(&func(
            " %m = memref.alloc() : memref<4xf32>\n %x = memref.load %m[%i] : memref<4xf32>\n %y = arith.addf %x, %v : f32",
        ));
    }

    #[test]
    fn the_operand_must_be_a_memref() {
        let c = run(&func(" %x = memref.load %v[%i] : f32"));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
        let c = run(&func(" %m = memref.alloc() : tensor<4xf32>"));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn dim() {
        let t = round_trip(&func(
            " %m = memref.alloc(%n) : memref<?xf32>\n %d = memref.dim %m, %i : memref<?xf32>\n %e = arith.addi %d, %i : index",
        ));
        assert!(t.contains("%d = memref.dim %m, %i : memref<?xf32>"), "{t}");
    }

    #[test]
    fn cast_forgets_or_fixes_dimensions() {
        let t = round_trip(&func(
            " %m = memref.alloc() : memref<4xf32>\n %c = memref.cast %m : memref<4xf32> to memref<?xf32>\n\
             %d = memref.cast %c : memref<?xf32> to memref<4xf32>",
        ));
        assert!(
            t.contains("memref.cast %m : memref<4xf32> to memref<?xf32>"),
            "{t}"
        );
    }

    #[test]
    fn cast_cannot_change_the_shape_for_real() {
        let c = run(&func(
            " %m = memref.alloc() : memref<4xf32>\n %c = memref.cast %m : memref<4xf32> to memref<5xf32>",
        ));
        assert!(has_code(&c, "E059"), "{}", c.diagnostics);
        let c = run(&func(
            " %m = memref.alloc() : memref<4xf32>\n %c = memref.cast %m : memref<4xf32> to memref<4xi32>",
        ));
        assert!(has_code(&c, "E059"), "{}", c.diagnostics);
        let c = run(&func(
            " %m = memref.alloc() : memref<4xf32>\n %c = memref.cast %m : memref<4xf32> to memref<2x2xf32>",
        ));
        assert!(has_code(&c, "E059"), "{}", c.diagnostics);
    }

    #[test]
    fn copy() {
        round_trip(&func(
            " %a = memref.alloc() : memref<4xf32>\n %b = memref.alloc() : memref<4xf32>\n memref.copy %a, %b : memref<4xf32> to memref<4xf32>",
        ));
    }

    #[test]
    fn flags_say_what_touches_memory() {
        use crate::parser::ir::flags::OpFlags;
        let c = run(&func(
            " %m = memref.alloc() : memref<4xf32>\n %x = memref.load %m[%i] : memref<4xf32>\n memref.store %x, %m[%i] : memref<4xf32>",
        ));
        let f = c.module.body_ops(c.module.root).next().unwrap();
        let ops: Vec<_> = c.module.body_ops(f).collect();
        assert!(c.module.op(ops[1]).flags.contains(OpFlags::MAY_LOAD));
        assert!(c.module.op(ops[2]).flags.contains(OpFlags::MAY_STORE));
    }

    #[test]
    fn a_loop_over_a_buffer() {
        round_trip(
            "func.func @sum(%m: memref<?xf32>, %n: index, %zero: f32) -> f32 {\n\
             %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n\
             %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (f32) {\n\
             %x = memref.load %m[%i] : memref<?xf32>\n %next = arith.addf %acc, %x : f32\n scf.yield %next : f32\n }\n\
             func.return %s : f32\n}",
        );
    }
}

mod tensor {
    use super::*;

    fn func(body: &str) -> String {
        format!("func.func @f(%i: index, %j: index, %n: index, %v: f32, %w: i32) {{\n{body}\n}}")
    }

    #[test]
    fn empty() {
        let t = round_trip(&func(
            " %a = tensor.empty() : tensor<4x4xf32>\n %b = tensor.empty(%n) : tensor<?x4xf32>",
        ));
        assert!(t.contains("%b = tensor.empty(%n) : tensor<?x4xf32>"), "{t}");
        let c = run(&func(" %b = tensor.empty() : tensor<?xf32>"));
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
    }

    #[test]
    fn extract_and_insert() {
        let t = round_trip(&func(
            " %t = tensor.empty() : tensor<4x4xf32>\n %x = tensor.extract %t[%i, %j] : tensor<4x4xf32>\n\
             %u = tensor.insert %x into %t[%j, %i] : tensor<4x4xf32>",
        ));
        assert!(
            t.contains("%x = tensor.extract %t[%i, %j] : tensor<4x4xf32>"),
            "{t}"
        );
        assert!(
            t.contains("%u = tensor.insert %x into %t[%j, %i] : tensor<4x4xf32>"),
            "{t}"
        );
    }

    #[test]
    fn indices_are_checked() {
        let c = run(&func(
            " %t = tensor.empty() : tensor<4x4xf32>\n %x = tensor.extract %t[%i] : tensor<4x4xf32>",
        ));
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
        let c = run(&func(
            " %t = tensor.empty() : tensor<4xf32>\n %x = tensor.extract %t[%w] : tensor<4xf32>",
        ));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn insert_checks_the_element_type() {
        let c = run(&func(
            " %t = tensor.empty() : tensor<4xf32>\n %u = tensor.insert %w into %t[%i] : tensor<4xf32>",
        ));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn splat() {
        let t = round_trip(&func(" %s = tensor.splat %v : tensor<4xf32>"));
        assert!(t.contains("%s = tensor.splat %v : tensor<4xf32>"), "{t}");
        let c = run(&func(" %s = tensor.splat %w : tensor<4xf32>"));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn from_elements() {
        let t = round_trip(&func(
            " %a = tensor.from_elements %v, %v : tensor<2xf32>\n %b = tensor.from_elements %v, %v, %v, %v : tensor<2x2xf32>",
        ));
        assert!(
            t.contains("tensor.from_elements %v, %v : tensor<2xf32>"),
            "{t}"
        );
        let c = run(&func(" %a = tensor.from_elements %v : tensor<2xf32>"));
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
    }

    #[test]
    fn dim_and_cast() {
        round_trip(&func(
            " %t = tensor.empty(%n) : tensor<?xf32>\n %d = tensor.dim %t, %i : tensor<?xf32>\n\
             %c = tensor.cast %t : tensor<?xf32> to tensor<4xf32>",
        ));
        let c = run(&func(
            " %t = tensor.empty() : tensor<4xf32>\n %c = tensor.cast %t : tensor<4xf32> to tensor<5xf32>",
        ));
        assert!(has_code(&c, "E059"), "{}", c.diagnostics);
    }

    #[test]
    fn a_memref_is_not_a_tensor() {
        let c = run(&func(" %t = tensor.empty() : memref<4xf32>"));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn tensors_are_pure() {
        use crate::parser::ir::flags::OpFlags;
        let c = run(&func(" %t = tensor.empty() : tensor<4xf32>"));
        let f = c.module.body_ops(c.module.root).next().unwrap();
        let op = c.module.body_ops(f).next().unwrap();
        assert!(c.module.op(op).flags.contains(OpFlags::PURE));
    }
}

mod type_def {
    use super::*;

    fn using(body: &str) -> String {
        format!("func.func @f(%a: i32) {{\n{body}\n}}")
    }

    #[test]
    fn a_definition_round_trips() {
        let t = round_trip("type.def @pair = tuple<!gen.t<0>, !gen.t<0>>");
        assert!(t.contains("type.def @pair = tuple<!gen.t<0>, !gen.t<0>>"), "{t}");
        let t = round_trip("type.def @point = tuple<i32, i32>");
        assert!(t.contains("type.def @point = tuple<i32, i32>"), "{t}");
        let t = round_trip("type.def @matrix = tensor<#gen.v<1>x#gen.v<2>x!gen.t<0>>");
        assert!(t.contains("tensor<#gen.v<1>x#gen.v<2>x!gen.t<0>>"), "{t}");
    }

    #[test]
    fn an_application_is_the_expanded_type() {
        let t = round_trip(&format!(
            "type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\n{}",
            using(" %x = \"d.make\"() : () -> @pair<i32>")
        ));
        assert!(t.contains("-> (tuple<i32, i32>)"), "{t}");
        assert!(
            !t.contains("@pair<i32>"),
            "nothing of the application is kept: {t}"
        );
    }

    #[test]
    fn applications_and_spelled_out_types_are_equal() {
        // the operand check passes only if both are the same interned type
        round_trip(&format!(
            "type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\n{}",
            using(
                " %x = \"d.make\"() : () -> @pair<i32>\n \"d.use\"(%x) : (tuple<i32, i32>) -> ()"
            )
        ));
    }

    #[test]
    fn constant_arguments_fill_dimensions() {
        let t = round_trip(&format!(
            "type.def @matrix = tensor<#gen.v<1>x#gen.v<2>x!gen.t<0>>\n{}",
            using(" %m = \"d.make\"() : () -> @matrix<f32, 4, 8>")
        ));
        assert!(t.contains("tensor<4x8xf32>"), "{t}");
    }

    #[test]
    fn a_definition_may_come_after_its_use() {
        let t = round_trip(&format!(
            "{}\ntype.def @pair = tuple<!gen.t<0>, !gen.t<0>>",
            using(" %x = \"d.make\"() : () -> @pair<i64>")
        ));
        assert!(t.contains("tuple<i64, i64>"), "{t}");
    }

    #[test]
    fn definitions_may_use_each_other_in_any_order() {
        let t = round_trip(&format!(
            "type.def @outer = tuple<@inner<!gen.t<0>>, !gen.t<0>>\ntype.def @inner = complex<!gen.t<0>>\n{}",
            using(" %x = \"d.make\"() : () -> @outer<f32>")
        ));
        assert!(t.contains("tuple<complex<f32>, f32>"), "{t}");
    }

    #[test]
    fn applications_nest() {
        let t = round_trip(&format!(
            "type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\n{}",
            using(" %x = \"d.make\"() : () -> @pair<@pair<i32>>")
        ));
        assert!(t.contains("tuple<tuple<i32, i32>, tuple<i32, i32>>"), "{t}");
    }

    #[test]
    fn a_function_can_pass_its_own_parameters_on() {
        let t = round_trip(
            "type.def @matrix = tensor<#gen.v<1>x#gen.v<2>x!gen.t<0>>\n\
             func.func @f(%m: @matrix<!gen.t<0>, #gen.v<1>, 4>) -> @matrix<!gen.t<0>, #gen.v<1>, 4> {\n func.return %m : tensor<#gen.v<1>x4x!gen.t<0>>\n}",
        );
        assert!(t.contains("tensor<#gen.v<1>x4x!gen.t<0>>"), "{t}");
    }

    #[test]
    fn a_recursive_definition_stays_nominal() {
        let t = round_trip(&format!(
            "type.def @list = tuple<!gen.t<0>, @list<!gen.t<0>>>\n{}",
            using(" %x = \"d.make\"() : () -> @list<i32>")
        ));
        assert!(t.contains("-> (@list<i32>)"), "{t}");
    }

    #[test]
    fn recursive_types_have_identity() {
        // the same application is one type; different arguments are different types
        round_trip(&format!(
            "type.def @list = tuple<!gen.t<0>, @list<!gen.t<0>>>\n{}",
            using(" %x = \"d.make\"() : () -> @list<i32>\n \"d.use\"(%x) : (@list<i32>) -> ()")
        ));
        let c = run(&format!(
            "type.def @list = tuple<!gen.t<0>, @list<!gen.t<0>>>\n{}",
            using(" %x = \"d.make\"() : () -> @list<i32>\n \"d.use\"(%x) : (@list<f32>) -> ()")
        ));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn the_body_sees_only_its_own_parameters() {
        // `U` belongs to the function, not to the definition
        let c = run(
            "type.def @bad = tuple<!gen.t<0>, U>\nfunc.func @f(%a: !gen.t<0>) {\n %x = \"d.make\"() : () -> @bad<i32>\n func.return\n}",
        );
        assert!(has_code(&c, "E096"), "{}", c.diagnostics);
    }

    #[test]
    fn the_wrong_number_of_arguments() {
        let c = run(&format!(
            "type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\n{}",
            using(" %x = \"d.make\"() : () -> @pair<i32, i32>")
        ));
        assert!(has_code(&c, "E102"), "{}", c.diagnostics);
        let c = run(&format!(
            "type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\n{}",
            using(" %x = \"d.make\"() : () -> @pair")
        ));
        assert!(has_code(&c, "E102"), "{}", c.diagnostics);
    }

    #[test]
    fn arguments_satisfy_their_constraints() {
        let c = run(&format!(
            "type.def @num = tuple<!gen.t<0: integer>, !gen.t<0: integer>>\n{}",
            using(" %x = \"d.make\"() : () -> @num<f32>")
        ));
        assert!(has_code(&c, "E103"), "{}", c.diagnostics);
        round_trip(&format!(
            "type.def @num = tuple<!gen.t<0: integer>, !gen.t<0: integer>>\n{}",
            using(" %x = \"d.make\"() : () -> @num<i8>")
        ));
    }

    #[test]
    fn a_type_where_a_constant_belongs() {
        let c = run(&format!(
            "type.def @v = vector<#gen.v<1>x!gen.t<0>>\n{}",
            using(" %x = \"d.make\"() : () -> @v<f32, i32>")
        ));
        assert!(has_code(&c, "E103"), "{}", c.diagnostics);
        let c = run(&format!(
            "type.def @v = vector<#gen.v<1>x!gen.t<0>>\n{}",
            using(" %x = \"d.make\"() : () -> @v<4, 4>")
        ));
        assert!(has_code(&c, "E103"), "{}", c.diagnostics);
    }

    #[test]
    fn an_unknown_definition() {
        let c = run(&using(" %x = \"d.make\"() : () -> @nope<i32>"));
        assert!(has_code(&c, "E063"), "{}", c.diagnostics);
        assert_eq!(
            c.diagnostics.matches("error[").count(),
            1,
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn definitions_in_modules_are_reached_by_path() {
        let t = round_trip(
            "module @lib {\n type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\n}\n\
             func.func @f() {\n %x = \"d.make\"() : () -> @lib::@pair<i32>\n func.return\n}",
        );
        assert!(t.contains("tuple<i32, i32>"), "{t}");
    }

    #[test]
    fn a_module_sees_its_own_definitions_by_bare_name() {
        round_trip(
            "module @lib {\n type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\n func.func @f() {\n %x = \"d.make\"() : () -> @pair<i32>\n func.return\n }\n}",
        );
        // but not the outer ones: lookup is in the nearest table only
        let c = run(
            "type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\nmodule @lib {\n func.func @f() {\n %x = \"d.make\"() : () -> @pair<i32>\n func.return\n }\n}",
        );
        assert!(has_code(&c, "E063"), "{}", c.diagnostics);
    }

    #[test]
    fn definitions_are_symbols() {
        let c = run("type.def @a = i32\ntype.def @a = i64");
        assert!(has_code(&c, "E064"), "{}", c.diagnostics);
        round_trip("type.def @a = i32\n\"d.use\"() {k = @a} : () -> ()");
    }

    #[test]
    fn a_definition_used_in_a_signature() {
        let t = round_trip(
            "type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\n\
             func.func private @make(i32) -> @pair<i32>\n",
        );
        assert!(t.contains("-> tuple<i32, i32>"), "{t}");
    }

    #[test]
    fn errors_in_a_body_are_reported_once() {
        let c = run(&format!(
            "type.def @bad = tuple<!gen.t<0>, wat>\n{}",
            using(" %x = \"d.make\"() : () -> @bad<i32>\n %y = \"d.make\"() : () -> @bad<i64>")
        ));
        assert_eq!(
            c.diagnostics.matches("error[E096]").count(),
            1,
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn mutual_recursion_through_applications() {
        // each mentions the other: both end up nominal where they close the cycle
        let c = run(&format!(
            "type.def @a = tuple<!gen.t<0>, @b<!gen.t<0>>>\ntype.def @b = tuple<!gen.t<0>, @a<!gen.t<0>>>\n{}",
            using(" %x = \"d.make\"() : () -> @a<i32>")
        ));
        assert!(!c.has_error, "{}", c.diagnostics);
    }
}

mod affine {
    use super::*;

    fn func(body: &str) -> String {
        format!("func.func @f(%i: index, %j: index, %n: index) {{\n{body}\n}}")
    }

    #[test]
    fn a_map_attribute_is_interned() {
        let t = round_trip("\"d.op\"() {m = #affine.map<(d0, d1) -> (d0 + d1)>} : () -> ()");
        assert!(t.contains("m = #affine.map<(d0, d1) -> (d0 + d1)>"), "{t}");
    }

    #[test]
    fn names_are_numbered_by_position() {
        let t = round_trip("\"d.op\"() {m = #affine.map<(i, j)[n] -> (i * 2 + n, j)>} : () -> ()");
        assert!(
            t.contains("#affine.map<(d0, d1)[s0] -> (d0 * 2 + s0, d1)>"),
            "{t}"
        );
    }

    #[test]
    fn equal_maps_are_one_attribute() {
        let a = dump("\"d.op\"() {m = #affine.map<(a) -> (a + 1)>} : () -> ()");
        let b = dump("\"d.op\"() {m = #affine.map<(x) -> (1 + x)>} : () -> ()");
        assert_eq!(a, b, "simplification makes these the same map");
    }

    #[test]
    fn sets() {
        let t = round_trip(
            "\"d.op\"() {s = #affine.set<(d0)[s0] : (d0 - 5 >= 0, s0 - d0 == 0)>} : () -> ()",
        );
        assert!(
            t.contains("#affine.set<(d0)[s0] : (d0 - 5 >= 0, s0 - d0 == 0)>"),
            "{t}"
        );
    }

    #[test]
    fn maps_in_aliases() {
        let t = round_trip(
            "#m = #affine.map<(d0) -> (d0 floordiv 2)>;\n\"d.op\"() {k = #m} : () -> ()",
        );
        assert!(
            t.contains("k = #affine.map<(d0) -> (d0 floordiv 2)>"),
            "{t}"
        );
    }

    #[test]
    fn affine_errors_are_diagnostics() {
        let c = run("\"d.op\"() {m = #affine.map<(d0, d1) -> (d0 * d1)>} : () -> ()");
        assert!(has_code(&c, "E105"), "{}", c.diagnostics);
        assert_eq!(
            c.diagnostics.matches("error[").count(),
            1,
            "{}",
            c.diagnostics
        );
        let c = run("\"d.op\"() {m = #affine.map<(d0) -> (d1)>} : () -> ()");
        assert!(has_code(&c, "E105"), "{}", c.diagnostics);
        let c = run("\"d.op\"() {m = #affine.map<(d0) -> (d0 floordiv 0)>} : () -> ()");
        assert!(has_code(&c, "E105"), "{}", c.diagnostics);
    }

    #[test]
    fn apply() {
        let t = round_trip(&func(
            " %a = affine.apply #affine.map<(d0, d1) -> (d0 + d1 * 2)>(%i, %j)\n\
             %b = affine.apply #affine.map<(d0)[s0] -> (d0 + s0)>(%i)[%n]",
        ));
        assert!(
            t.contains("%a = affine.apply #affine.map<(d0, d1) -> (d0 + d1 * 2)>(%i, %j)"),
            "{t}"
        );
        assert!(
            t.contains("%b = affine.apply #affine.map<(d0)[s0] -> (d0 + s0)>(%i)[%n]"),
            "{t}"
        );
    }

    #[test]
    fn apply_checks_the_arity() {
        let c = run(&func(
            " %a = affine.apply #affine.map<(d0, d1) -> (d0 + d1)>(%i)",
        ));
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
        let c = run(&func(
            " %a = affine.apply #affine.map<(d0)[s0] -> (d0 + s0)>(%i)",
        ));
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
    }

    #[test]
    fn apply_wants_one_result() {
        let c = run(&func(
            " %a = affine.apply #affine.map<(d0) -> (d0, d0)>(%i)",
        ));
        assert!(has_code(&c, "E105"), "{}", c.diagnostics);
    }

    #[test]
    fn apply_operands_are_indices() {
        let c = run("func.func @f(%v: f32) {\n %a = affine.apply #affine.map<(d0) -> (d0)>(%v)\n}");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn for_loops_with_constant_bounds() {
        let t = round_trip(&func(
            " affine.for %k = 0 to 10 {\n %x = arith.addi %k, %k : index\n }",
        ));
        assert!(t.contains("affine.for %k = 0 to 10 {"), "{t}");
        let t = round_trip(&func(" affine.for %k = 2 to 20 step 4 {\n }"));
        assert!(t.contains("affine.for %k = 2 to 20 step 4 {"), "{t}");
    }

    #[test]
    fn for_loops_with_value_bounds() {
        let t = round_trip(&func(
            " affine.for %k = %i to %n {\n }\n affine.for %m = 0 to %n {\n }\n affine.for %q = %i to 8 step 2 {\n }",
        ));
        assert!(t.contains("affine.for %k = %i to %n {"), "{t}");
        assert!(t.contains("affine.for %m = 0 to %n {"), "{t}");
        assert!(t.contains("affine.for %q = %i to 8 step 2 {"), "{t}");
    }

    #[test]
    fn the_step_must_be_a_constant() {
        let c = run(&func(" affine.for %k = 0 to 10 step %n {\n }"));
        assert!(c.has_error, "{}", c.diagnostics);
    }

    #[test]
    fn for_bounds_are_indices() {
        let c = run("func.func @f(%v: f32) {\n affine.for %k = %v to 10 {\n }\n}");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn nested_loops_use_both_variables() {
        round_trip(&func(
            " affine.for %a = 0 to 4 {\n affine.for %b = 0 to 4 {\n %s = affine.apply #affine.map<(d0, d1) -> (d0 * 4 + d1)>(%a, %b)\n }\n }",
        ));
    }

    #[test]
    fn a_variable_stays_inside_its_loop() {
        let c = run(&func(
            " affine.for %k = 0 to 4 {\n }\n %x = arith.addi %k, %k : index",
        ));
        assert!(has_code(&c, "E054"), "{}", c.diagnostics);
    }

    #[test]
    fn the_implicit_yield_is_in_the_ir() {
        let c = run(&func(" affine.for %k = 0 to 4 {\n }"));
        let f = c.module.body_ops(c.module.root).next().unwrap();
        let entry = c.module.region(c.module.op(f).regions[0]).blocks[0];
        let lp = c.module.block_ops(entry).next().unwrap();
        let body = c.module.region(c.module.op(lp).regions[0]).blocks[0];
        let tail = c.module.block_tail(body);
        assert_eq!(c.module.get_string(c.module.op(tail).name), "affine.yield");
    }
}

mod spans {
    use super::*;

    /// The run of `^` under the first source line of the first diagnostic.
    fn marker(c: &Converted) -> usize {
        c.diagnostics
            .lines()
            .find(|l| l.contains('┆'))
            .map(|l| l.chars().filter(|&ch| ch == '^').count())
            .unwrap_or(0)
    }

    #[test]
    fn a_block_label_is_marked_whole() {
        let c = run("func.func @f() {\n cf.br ^next\n}");
        assert!(has_code(&c, "E079"), "{}", c.diagnostics);
        assert_eq!(marker(&c), "^next".len(), "{}", c.diagnostics);
        // in the generic form too
        let c = run("\"d.op\"() ({ ^bb0: \"cf.br\"()[^nowhere] : () -> () }) : () -> ()");
        assert_eq!(marker(&c), "^nowhere".len(), "{}", c.diagnostics);
    }

    #[test]
    fn an_operand_is_marked_whole() {
        let c = run("\"d.op\"(%value) : (i32) -> ()");
        assert!(has_code(&c, "E054"), "{}", c.diagnostics);
        assert_eq!(marker(&c), "%value".len(), "{}", c.diagnostics);
        let c = run("func.func @f(%a: i32, %f: f32) {\n %r = arith.addi %a, %f : i32\n}");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
        assert_eq!(marker(&c), "%f".len(), "{}", c.diagnostics);
    }

    #[test]
    fn a_result_group_is_marked_whole() {
        let c = run("%r:2 = \"d.op\"() : () -> i32");
        assert!(has_code(&c, "E085"), "{}", c.diagnostics);
    }

    #[test]
    fn an_op_name_is_marked_whole() {
        // a dotted custom name is several tokens
        let c = run("func.func @f(%a: i32) {\n %r = arith.addi %a : i32\n}");
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
        assert_eq!(marker(&c), "arith.addi".len(), "{}", c.diagnostics);
        // a generic name is one string token
        let c = run("func.func private @g(i32)\nfunc.func @f() {\n func.call @g() : () -> ()\n}");
        assert!(
            has_code(&c, "E065") || has_code(&c, "E052"),
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn a_type_is_marked_whole() {
        let c = run("\"d.op\"() : () -> tensor<2xwat>");
        assert!(has_code(&c, "E096"), "{}", c.diagnostics);
        assert!(marker(&c) >= "wat".len(), "{}", c.diagnostics);
        let c = run("\"d.op\"() : () -> (wat)");
        assert_eq!(marker(&c), "wat".len(), "{}", c.diagnostics);
    }

    #[test]
    fn a_symbol_path_is_marked_whole() {
        let c = run_verified("\"d.op\"() {k = @outer::@inner} : () -> ()");
        assert!(has_code(&c, "E063"), "{}", c.diagnostics);
        assert_eq!(marker(&c), "@outer".len(), "{}", c.diagnostics);
        let c = run_verified("\"d.op\"() {k = @nothing} : () -> ()");
        assert_eq!(marker(&c), "@nothing".len(), "{}", c.diagnostics);
    }

    #[test]
    fn a_duplicate_block_label_is_marked_whole() {
        let c = run(
            "\"d.op\"() ({ ^bb0: \"d.a\"() : () -> () ^bb0: \"d.b\"() : () -> () }) : () -> ()",
        );
        assert!(has_code(&c, "E077"), "{}", c.diagnostics);
        assert_eq!(marker(&c), "^bb0".len(), "{}", c.diagnostics);
    }

    #[test]
    fn a_defined_after_use_mismatch_has_its_own_message() {
        let c = run("\"d.use\"(%x) : (i32) -> ()\n%x = \"d.def\"() : () -> f32");
        assert!(has_code(&c, "E106"), "{}", c.diagnostics);
        assert!(
            c.diagnostics.contains("%x was used as"),
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn a_literal_out_of_range_is_marked_whole() {
        let c = run("\"d.op\"() {k = 300 : i8} : () -> ()");
        assert!(has_code(&c, "E089"), "{}", c.diagnostics);
        assert!(marker(&c) >= "300".len(), "{}", c.diagnostics);
    }
}

mod asm {
    use super::*;

    /// Runs `body` inside a function that has the usual operands `%a`, `%b`, `%p`, `%v` as `i64`.
    fn func(body: &str) -> String {
        format!("func.func @f(%a: i64, %b: i64, %p: i64, %v: i64) {{\n{body}\n}}")
    }

    fn line(t: &str, needle: &str) {
        assert!(t.contains(needle), "missing {needle:?} in:\n{t}");
    }

    #[test]
    fn the_whole_reference_example_converts_and_prints_to_a_fixed_point() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/dil/asm_reference.dil"
        ))
        .unwrap();
        round_trip(&src);
    }

    #[test]
    fn a_block_with_an_interface() {
        let t = round_trip(&func(
            " %s = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) volatile {\n adds x0, x0, x1\n }\n func.return",
        ));
        line(
            &t,
            "%s = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) volatile {",
        );
        line(&t, "adds x0, x0, x1");
    }

    #[test]
    fn inputs_are_operands_and_outputs_are_results() {
        let c = run(&func(
            " %s = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {\n nop\n }",
        ));
        assert!(!c.has_error, "{}", c.diagnostics);
        let f = c.module.body_ops(c.module.root).next().unwrap();
        let block = c.module.body_ops(f).next().unwrap();
        let op = c.module.op(block);
        assert_eq!(op.operands.len(), 2);
        assert_eq!(op.results.len(), 1);
        assert_eq!(op.regions.len(), 1);
        use crate::parser::ir::op::RegionKind;
        assert_eq!(c.module.region(op.regions[0]).kind, RegionKind::Asm);
    }

    #[test]
    fn virtual_registers_keep_their_class() {
        let t = round_trip(&func(
            " %r = asm.block aarch64 ins(gp64 $t = %v) outs(x0 : i64) {\n mov x0, $t\n }",
        ));
        line(&t, "ins(gp64 $t = %v)");
        line(&t, "mov x0, $t");
    }

    #[test]
    fn clobbers_are_kept_as_written() {
        let t = round_trip(&func(
            " asm.block aarch64 clobbers(x9, memory) { nop }\n asm.block aarch64 clobbers exact(nzcv) { nop }\n asm.block aarch64 clobbers exact() { nop }",
        ));
        line(&t, "clobbers(x9, memory)");
        line(&t, "clobbers exact(nzcv)");
        line(&t, "clobbers exact()");
    }

    #[test]
    fn modifiers_and_attributes() {
        let t = round_trip(&func(
            " asm.block aarch64 volatile pure readonly attributes {tag = 1} { nop }",
        ));
        line(&t, "volatile pure readonly attributes {tag = 1}");
    }

    #[test]
    fn empty_bodies() {
        round_trip(&func(" asm.block aarch64 { }"));
    }

    #[test]
    fn instruction_operands_of_every_kind() {
        let t = round_trip(&func(
            " asm.block aarch64 {\n mov x0, #-4\n add x0, x1, #0x10\n fmov d0, 1.5\n csel x0, x1, x2, eq\n \
             ld1 {v0.4s, v1.4s}, [x0]\n fadd v0.4s, v1.4s, v2.4s\n bl @printf\n b.eq done\n }",
        ));
        for needle in [
            "mov x0, #-4",
            "add x0, x1, #0x10",
            "fmov d0, 1.5",
            "csel x0, x1, x2, eq",
            "ld1 {v0.4s, v1.4s}, [x0]",
            "fadd v0.4s, v1.4s, v2.4s",
            "bl @printf",
            "b.eq done",
        ] {
            line(&t, needle);
        }
    }

    #[test]
    fn memory_operands() {
        let t = round_trip(&func(
            " asm.block aarch64 {\n ldr x0, [x1]\n ldr x0, [x1, #8]\n ldr x0, [x1, #8]!\n ldr x0, [x1, x2, lsl #3]\n str xzr, [x2, #-16]\n }",
        ));
        for needle in [
            "ldr x0, [x1]",
            "ldr x0, [x1, #8]",
            "ldr x0, [x1, #8]!",
            "ldr x0, [x1, x2, lsl #3]",
            "str xzr, [x2, #-16]",
        ] {
            line(&t, needle);
        }
    }

    #[test]
    fn x86_style_addressing() {
        let t = round_trip(&func(
            " asm.block x86_64 {\n mov rax, [rbx + rcx*4 + 8] : i64\n lea rax, [rbx - 8]\n }",
        ));
        line(&t, "mov rax, [rbx + rcx*4 + 8] : i64");
        line(&t, "lea rax, [rbx - 8]");
    }

    #[test]
    fn displacement_addressing() {
        let t = round_trip(&func(
            " asm.block riscv64 {\n lw a0, 8(a1)\n sw a0, -4(sp)\n addi a0, a0, -4\n }",
        ));
        line(&t, "lw a0, 8(a1)");
        line(&t, "sw a0, -4(sp)");
        line(&t, "addi a0, a0, -4");
    }

    #[test]
    fn prefixes_predicates_and_decorators() {
        let t = round_trip(&func(
            " asm.block x86_64 {\n lock xadd [rax], rbx\n vaddps zmm0 {k1}, zmm1, zmm2\n }\n asm.block ptx {\n @%p1 bra L1\n @!%p1 ret\n L1:\n ret\n }",
        ));
        line(&t, "lock xadd");
        line(&t, "vaddps zmm0 {k1}, zmm1, zmm2");
        line(&t, "@%p1 bra L1");
        line(&t, "@!%p1 ret");
        line(&t, "L1:");
    }

    #[test]
    fn labels_directives_and_raw_words() {
        let t = round_trip(&func(
            " asm.block aarch64 {\n 1:\n b 1b\n .align 4\n .inst 0xd503201f, 3\n }\n asm.block ptx {\n .reg .pred %p1\n }",
        ));
        line(&t, "1:");
        line(&t, "b 1b");
        line(&t, ".align 4");
        line(&t, ".reg .pred %p1");
        line(&t, ".inst 3573751839, 3");
    }

    #[test]
    fn the_body_has_no_ssa_values() {
        let c = run(&func(" asm.block aarch64 ins(x0 = %a) { nop }"));
        let f = c.module.body_ops(c.module.root).next().unwrap();
        let block = c.module.body_ops(f).next().unwrap();
        let region = c.module.op(block).regions[0];
        let b = c.module.region(region).blocks[0];
        for op in c.module.block_ops(b) {
            assert!(c.module.op(op).operands.is_empty());
            assert!(c.module.op(op).results.is_empty());
        }
    }

    #[test]
    fn operand_lists_live_beside_the_ops() {
        let c = run(&func(" asm.block aarch64 { add x0, x1, x2 }"));
        assert_eq!(c.module.asm_operands.len(), 1);
        assert_eq!(c.module.asm_operands[0].len(), 3);
    }

    #[test]
    fn an_unknown_architecture_is_reported_once() {
        let c = run(&func(" asm.block z80 { nop }"));
        assert!(has_code(&c, "E095"), "{}", c.diagnostics);
    }

    #[test]
    fn inputs_and_outputs_are_checked_like_any_operand() {
        let c = run(&func(" asm.block aarch64 ins(x0 = %nope) { nop }"));
        assert!(has_code(&c, "E054"), "{}", c.diagnostics);
    }

    #[test]
    fn results_follow_the_outputs() {
        let c = run(&func(
            " %a2, %b2 = asm.block aarch64 outs(x0 : i64) { nop }",
        ));
        assert!(has_code(&c, "E085"), "{}", c.diagnostics);
    }

    #[test]
    fn asm_next_to_other_ops() {
        round_trip(
            "func.func @f(%a: i64) -> i64 {\n %s = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n add x0, x0, x0\n }\n \
             %t = arith.addi %s, %a : i64\n func.return %t : i64\n}",
        );
    }
}

mod small {
    use super::*;

    #[test]
    fn location_aliases() {
        let t = round_trip("#l = loc(\"f\":1:2);\n\"d.op\"() : () -> () loc(#l)");
        assert!(t.contains("loc(\"f\":1:2)"), "{t}");
        assert!(!t.contains("#l"), "{t}");
    }

    #[test]
    fn location_aliases_nest() {
        let t = round_trip(
            "#a = loc(\"a\":1:1);\n#b = loc(\"b\":2:2);\n\"d.op\"() : () -> () loc(callsite(#a at #b))",
        );
        assert!(t.contains("loc(callsite(\"a\":1:1 at \"b\":2:2))"), "{t}");
        round_trip("#a = loc(\"a\":1:1);\n\"d.op\"() : () -> () loc(fused[#a, unknown])");
    }

    #[test]
    fn location_alias_errors() {
        let c = run("\"d.op\"() : () -> () loc(#nope)");
        assert!(has_code(&c, "E082"), "{}", c.diagnostics);
        let c = run("#a = 1;\n\"d.op\"() : () -> () loc(#a)");
        assert!(has_code(&c, "E083"), "{}", c.diagnostics);
    }

    #[test]
    fn a_location_alias_may_follow_its_use() {
        round_trip("\"d.op\"() : () -> () loc(#l)\n#l = loc(\"f\":3:4);");
    }

    #[test]
    fn characters_are_their_code_points() {
        let t = round_trip("\"d.op\"() {c = 'a', d = 'Z'} : () -> ()");
        assert!(t.contains("c = 97"), "{t}");
        assert!(t.contains("d = 90"), "{t}");
        let t = round_trip("\"d.op\"() {c = 'a' : i8} : () -> ()");
        assert!(t.contains("c = 97 : i8"), "{t}");
    }

    #[test]
    fn unranked_tensors_and_memrefs() {
        let t = round_trip("\"d.op\"() : () -> (tensor<*xf32>, memref<*xi8>)");
        assert!(t.contains("tensor<*xf32>"), "{t}");
        assert!(t.contains("memref<*xi8>"), "{t}");
        let t = round_trip("func.func @f(%a: tensor<*x!gen.t<0>>) {\n func.return\n}");
        assert!(t.contains("tensor<*x!gen.t<0>>"), "{t}");
    }

    #[test]
    fn unranked_types_are_types_of_their_own() {
        // a ranked tensor is not an unranked one
        let c =
            run("%a = \"d.make\"() : () -> tensor<*xf32>\n\"d.use\"(%a) : (tensor<4xf32>) -> ()");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn vectors_cannot_be_unranked() {
        let c = run("\"d.op\"() : () -> vector<*xf32>");
        assert!(has_code(&c, "E097"), "{}", c.diagnostics);
    }

    #[test]
    fn sparse_attributes() {
        let t = round_trip(
            "\"d.op\"() {s = sparse<[[0, 0], [1, 2]], [1.5, 2.5]> : tensor<2x3xf32>} : () -> ()",
        );
        assert!(
            t.contains("sparse<[[0, 0], [1, 2]], [1.5, 2.5]> : tensor<2x3xf32>"),
            "{t}"
        );
    }

    #[test]
    fn sparse_checks_the_rank_and_the_count() {
        let c = run("\"d.op\"() {s = sparse<[[0]], [1.0]> : tensor<2x3xf32>} : () -> ()");
        assert!(has_code(&c, "E097"), "{}", c.diagnostics);
        let c =
            run("\"d.op\"() {s = sparse<[[0, 0], [1, 1]], [1.0]> : tensor<2x3xf32>} : () -> ()");
        assert!(has_code(&c, "E099"), "{}", c.diagnostics);
        let c = run("\"d.op\"() {s = sparse<[[0, 0]], [1.0]> : i32} : () -> ()");
        assert!(has_code(&c, "E097"), "{}", c.diagnostics);
    }

    // MARK: Traits

    const NUMERIC: &str = "type.trait @numeric = integer, float\n";

    #[test]
    fn a_user_trait_round_trips() {
        let t = round_trip(NUMERIC);
        assert!(t.contains("type.trait @numeric = integer, float"), "{t}");
    }

    #[test]
    fn a_trait_constrains_a_parameter() {
        let t = round_trip(&format!(
            "{NUMERIC}func.func @id(%a: !gen.t<0: numeric>) -> !gen.t<0: numeric> {{\n func.return %a : !gen.t<0: numeric>\n}}\n\
             func.func @m(%x: i32, %y: f32) {{\n %a = func.call @id<i32>(%x) : (i32) -> i32\n %b = func.call @id(%y) : (f32) -> f32\n func.return\n}}"
        ));
        assert!(t.contains("@id(%a: !gen.t<0: numeric>)"), "{t}");
    }

    #[test]
    fn a_type_outside_the_trait_is_rejected() {
        let c = run(&format!(
            "{NUMERIC}func.func @id(%a: !gen.t<0: numeric>) -> !gen.t<0: numeric> {{\n func.return %a : !gen.t<0: numeric>\n}}\n\
             func.func @m(%t: tensor<4xf32>) {{\n %a = func.call @id(%t) : (tensor<4xf32>) -> tensor<4xf32>\n func.return\n}}"
        ));
        assert!(has_code(&c, "E103"), "{}", c.diagnostics);
        assert!(c.diagnostics.contains("numeric"), "{}", c.diagnostics);
    }

    #[test]
    fn a_trait_may_be_defined_after_it_is_used() {
        round_trip(&format!(
            "func.func @id(%a: !gen.t<0: numeric>) -> !gen.t<0: numeric> {{\n func.return %a : !gen.t<0: numeric>\n}}\n{NUMERIC}"
        ));
    }

    #[test]
    fn traits_are_built_from_traits() {
        round_trip(
            "type.trait @whole = integer\ntype.trait @everything = whole, float\n\
             func.func @id(%a: !gen.t<0: everything>) -> !gen.t<0: everything> {\n func.return %a : !gen.t<0: everything>\n}",
        );
    }

    #[test]
    fn an_unknown_member_is_reported() {
        let c = run("type.trait @bad = integer, wat");
        assert!(has_code(&c, "E107"), "{}", c.diagnostics);
    }

    #[test]
    fn a_trait_that_includes_itself_is_reported() {
        let c = run("type.trait @loop = loop");
        assert!(has_code(&c, "E107"), "{}", c.diagnostics);
    }

    #[test]
    fn what_a_trait_allows_in_a_body() {
        // `whole` is just `integer`, so the bit ops are fine on it
        round_trip(
            "type.trait @whole = integer\nfunc.func @f(%a: !gen.t<0: whole>) -> !gen.t<0: whole> {\n %r = gen.xor %a, %a : !gen.t<0: whole>\n func.return %r : !gen.t<0: whole>\n}",
        );
        // a concrete op is refused on a parameter, whatever its trait
        let c = run(&format!(
            "{NUMERIC}func.func @f(%a: !gen.t<0: numeric>) -> !gen.t<0: numeric> {{\n %r = arith.addi %a, %a : !gen.t<0: numeric>\n func.return %r : !gen.t<0: numeric>\n}}"
        ));
        assert!(has_code(&c, "E244"), "{}", c.diagnostics);
    }

    #[test]
    fn a_parameter_satisfies_what_its_trait_implies() {
        round_trip(&format!(
            "{NUMERIC}func.func @num(%a: !gen.t<0: numeric>) -> !gen.t<0: numeric> {{\n func.return %a : !gen.t<0: numeric>\n}}\n\
             func.func @outer(%a: !gen.t<0: integer>) -> !gen.t<0: integer> {{\n %r = func.call @num<!gen.t<0: integer>>(%a) : (!gen.t<0: integer>) -> !gen.t<0: integer>\n func.return %r : !gen.t<0: integer>\n}}"
        ));
        let c = run(&format!(
            "type.trait @only_int = integer\nfunc.func @int(%a: !gen.t<0: only_int>) -> !gen.t<0: only_int> {{\n func.return %a : !gen.t<0: only_int>\n}}\n\
             {NUMERIC}func.func @outer(%a: !gen.t<0: numeric>) -> !gen.t<0: numeric> {{\n %r = func.call @int<!gen.t<0: numeric>>(%a) : (!gen.t<0: numeric>) -> !gen.t<0: numeric>\n func.return %r : !gen.t<0: numeric>\n}}"
        ));
        assert!(has_code(&c, "E103"), "{}", c.diagnostics);
    }

    #[test]
    fn an_unknown_trait_is_a_type() {
        // a bound that is no trait is reported as an unknown type
        let c = run("func.func @f(%a: !gen.t<0: wat>) {\n func.return\n}");
        assert!(has_code(&c, "E096"), "{}", c.diagnostics);
    }

    // MARK: where

    #[test]
    fn where_names_a_type() {
        let t = round_trip(
            "func.func @f(%a: M) -> M where M = tensor<4x!gen.t<0>> {\n func.return %a : M\n}",
        );
        assert!(t.contains("(%a: tensor<4x!gen.t<0>>) -> tensor<4x!gen.t<0>>"), "{t}");
    }

    #[test]
    fn where_bindings_see_earlier_ones() {
        let t = round_trip(
            "func.func @f(%a: B) where A = tuple<!gen.t<0>, !gen.t<0>>, B = complex<f32> {\n func.return\n}",
        );
        assert!(t.contains("complex<f32>"), "{t}");
        round_trip(
            "func.func @g(%a: B) where A = tuple<!gen.t<0>, !gen.t<0>>, B = tuple<A, A> {\n func.return\n}",
        );
    }

    #[test]
    fn where_names_are_local() {
        let c = run(
            "func.func @f(%a: M) where M = i32 {\n func.return\n}\nfunc.func @g(%b: M) {\n func.return\n}",
        );
        assert!(has_code(&c, "E096"), "{}", c.diagnostics);
        assert_eq!(
            c.diagnostics.matches("error[").count(),
            1,
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn where_works_without_generics() {
        let t = round_trip(
            "func.func @f(%a: P) -> P where P = tuple<i32, i32> {\n func.return %a : P\n}",
        );
        assert!(t.contains("tuple<i32, i32>"), "{t}");
    }

    #[test]
    fn where_with_attributes_and_a_declaration() {
        round_trip("func.func private @ext(P) -> P where P = tuple<i32, f32> attributes {inline}");
    }
}

mod robustness {
    use super::*;

    #[test]
    fn truncated_inputs_never_panic() {
        let src = "!t = tensor<2x?xf32>;\n#a = {k = [1, 2], d = dense<[1, 2]> : tensor<2xi8>};\n\
                   %r:2 = \"d.op\"(%x) ({ ^bb0(%x: i32): \"d.y\"(%x)[^bb1] : (i32) -> () ^bb1: \
                   \"d.q\"() : () -> () }) {k = #a} : (i32) -> (!t, i32) loc(\"f\":1:2)";
        for end in 0..=src.len() {
            if !src.is_char_boundary(end) {
                continue;
            }
            let _ = run(&src[..end]);
        }
    }

    #[test]
    fn single_character_deletions_never_panic() {
        let src = "%r:2 = \"d.op\"(%x) ({ ^bb0(%x: i32): \"d.y\"(%x)[^bb1] : (i32) -> () ^bb1: \
                   \"d.q\"() : () -> () }) {k = [1, dense<[1]> : tensor<1xi8>]} : (i32) -> (i32, i32)";
        for i in 0..src.len() {
            if !src.is_char_boundary(i) || !src.is_char_boundary(i + 1) {
                continue;
            }
            let mut s = String::from(&src[..i]);
            s.push_str(&src[i + 1..]);
            let _ = run(&s);
        }
    }
}

#[cfg(test)]
mod trailing_comment_tests {
    use super::*;

    #[test]
    fn a_trailing_comment_does_not_swallow_the_next_line() {
        let t = round_trip("type.def @p = i32 // note\ntype.def @q = i32\n");
        assert!(t.contains("@q"), "{t}");
    }
}

#[cfg(test)]
mod aggregate_tests {
    use super::*;

    const POINT: &str = "struct<x: f32, y: f32>";

    #[test]
    fn struct_types_round_trip() {
        let t = round_trip(&format!("func.func @f(%p: {POINT}) {{\n func.return\n}}"));
        assert!(t.contains(POINT), "{t}");
    }

    #[test]
    fn an_empty_struct_is_allowed() {
        round_trip("func.func @f(%p: struct<>) {\n func.return\n}");
    }

    #[test]
    fn equal_field_lists_are_one_type() {
        // a pass-through call only type-checks when both spellings intern to one type
        round_trip(&format!(
            "type.def @point = {POINT}\n\
             func.func @id(%p: @point) -> {POINT} {{\n func.return %p : {POINT}\n}}"
        ));
    }

    #[test]
    fn field_order_and_layout_matter() {
        let c = run(&format!(
            "func.func @f(%p: {POINT}) -> struct<y: f32, x: f32> {{\n func.return %p : struct<y: f32, x: f32>\n}}"
        ));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
        let c = run(&format!(
            "func.func @f(%p: {POINT}) -> struct<reorder, x: f32, y: f32> {{\n func.return %p : struct<reorder, x: f32, y: f32>\n}}"
        ));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn a_duplicate_field_is_rejected() {
        let c = run("func.func @f(%p: struct<x: f32, x: i32>) {\n func.return\n}");
        assert!(has_code(&c, "E108"), "{}", c.diagnostics);
    }

    #[test]
    fn a_field_type_may_be_a_parameter() {
        let t = round_trip(
            "type.def @bits = struct<i: i32, f: !gen.t<0>>\n\
             func.func @f(%b: @bits<f32>) {\n func.return\n}",
        );
        assert!(t.contains("struct<i: i32, f: f32>"), "{t}");
    }

    #[test]
    fn a_generic_function_binds_through_a_field() {
        round_trip(
            "func.func @first(%p: struct<a: !gen.t<0>, b: !gen.t<0>>) -> !gen.t<0> {\n\
             %a = struct.extract %p, a : struct<a: !gen.t<0>, b: !gen.t<0>>\n func.return %a : !gen.t<0>\n}\n\
             func.func @m(%p: struct<a: i32, b: i32>) -> i32 {\n\
             %r = func.call @first(%p) : (struct<a: i32, b: i32>) -> i32\n func.return %r : i32\n}",
        );
    }

    #[test]
    fn struct_ops_round_trip() {
        let t = round_trip(&format!(
            "func.func @f(%a: f32, %b: f32) -> f32 {{\n\
             %p = struct.make %a, %b : {POINT}\n\
             %x = struct.extract %p, x : {POINT}\n\
             %q = struct.insert %b into %p, y : {POINT}\n\
             %y = struct.extract %q, y : {POINT}\n\
             %s = arith.addf %x, %y : f32\n func.return %s : f32\n}}"
        ));
        assert!(t.contains("struct.insert %b into %p, y"), "{t}");
    }

    #[test]
    fn make_checks_count_and_types() {
        let c = run(&format!(
            "func.func @f(%a: f32) {{\n %p = struct.make %a : {POINT}\n func.return\n}}"
        ));
        assert!(has_code(&c, "E052"), "{}", c.diagnostics);
        let c = run(&format!(
            "func.func @f(%a: f32, %b: i32) {{\n %p = struct.make %a, %b : {POINT}\n func.return\n}}"
        ));
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }

    #[test]
    fn an_unknown_field_is_rejected_at_the_field() {
        let c = run(&format!(
            "func.func @f(%p: {POINT}) {{\n %z = struct.extract %p, nope : {POINT}\n func.return\n}}"
        ));
        assert!(has_code(&c, "E071"), "{}", c.diagnostics);
        assert!(c.diagnostics.contains("nope"), "{}", c.diagnostics);
    }

    #[test]
    fn an_op_on_a_struct_needs_a_struct_type() {
        let c = run("func.func @f(%a: f32) {\n %w = struct.make %a : f32\n func.return\n}");
        assert!(has_code(&c, "E051"), "{}", c.diagnostics);
    }
}

mod control_extras {
    use super::*;

    #[test]
    fn assert_func_constant_and_indirect_calls_print_as_written() {
        let t = round_trip(
            "func.func @add(%a: i32, %b: i32) -> i32 {\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}\n\
             func.func @f(%x: i32, %ok: i1) -> i32 {\n cf.assert %ok, \"x must be positive\"\n \
             %fn = func.constant @add : (i32, i32) -> i32\n %r = func.call_indirect %fn(%x, %x) : (i32, i32) -> i32\n func.return %r : i32\n}",
        );
        assert!(t.contains("cf.assert %ok, \"x must be positive\""), "{t}");
        assert!(
            t.contains("%fn = func.constant @add : (i32, i32) -> (i32)"),
            "{t}"
        );
        assert!(
            t.contains("%r = func.call_indirect %fn(%x, %x) : (i32, i32) -> (i32)"),
            "{t}"
        );
    }

    #[test]
    fn contract_clauses_print_as_written_and_take_an_i1() {
        let src = "func.func @f(%ok: i1, %n: i64) {\n contract.requires %ok, f\"bad {%n}\"\n contract.ensures %ok, \"owed\"\n func.return\n}";
        let t = round_trip(src);
        assert!(t.contains("contract.requires %ok, f\"bad {%n}\""), "{t}");
        assert!(t.contains("contract.ensures %ok, \"owed\""), "{t}");
        for op in ["contract.requires", "contract.ensures"] {
            let c = run(&format!("func.func @f(%x: i32) {{\n {op} %x, \"m\"\n}}"));
            assert!(c.has_error, "{op} takes an i1: {}", c.diagnostics);
        }
    }

    #[test]
    fn an_indirect_call_has_the_arguments_its_type_says() {
        let c = run(
            "func.func @f(%x: i32, %g: (i32, i32) -> i32) -> i32 {\n %r = func.call_indirect %g(%x) : (i32, i32) -> i32\n func.return %r : i32\n}",
        );
        assert!(c.has_error, "{}", c.diagnostics);
        let c = run("func.func @f(%x: i32, %ok: i32) {\n cf.assert %ok, \"m\"\n}");
        assert!(c.has_error, "an assertion takes an i1: {}", c.diagnostics);
    }
}

mod vector {
    use super::*;

    fn lanes(body: &str) -> String {
        format!(
            "func.func @f(%x: f32, %i: index, %a: vector<4xf32>, %b: vector<4xf32>, %n: i32) {{\n{body}\n}}"
        )
    }

    #[test]
    fn vector_ops_print_as_they_are_written() {
        let t = round_trip(&lanes(
            " %s = vector.splat %x : vector<4xf32>\n %r = vector.broadcast %x : f32 to vector<4xf32>\n %f = vector.fma %a, %b, %s : vector<4xf32>\n \
             %e = vector.extractelement %f[%i] : vector<4xf32>\n %w = vector.insertelement %e, %r[%i] : vector<4xf32>\n \
             %t = vector.reduction <add>, %w : vector<4xf32> into f32\n %m = vector.reduction maxnumf, %a : vector<4xf32> into f32",
        ));
        for needle in [
            "%s = vector.splat %x : vector<4xf32>",
            "%r = vector.broadcast %x : f32 to vector<4xf32>",
            "%f = vector.fma %a, %b, %s : vector<4xf32>",
            "%e = vector.extractelement %f[%i] : vector<4xf32>",
            "%w = vector.insertelement %e, %r[%i] : vector<4xf32>",
            "%t = vector.reduction <add>, %w : vector<4xf32> into f32",
        ] {
            assert!(t.contains(needle), "{needle}: {t}");
        }
    }

    #[test]
    fn the_lanes_and_the_scalar_must_agree() {
        // a splat of an integer into a float vector
        assert!(run(&lanes(" %s = vector.splat %n : vector<4xf32>")).has_error);
        // a reduction gives the element type
        assert!(
            run(&lanes(
                " %t = vector.reduction add, %a : vector<4xf32> into i32"
            ))
            .has_error
        );
        // and has a kind it knows
        assert!(
            run(&lanes(
                " %t = vector.reduction average, %a : vector<4xf32> into f32"
            ))
            .has_error
        );
        // an element is picked by an index
        assert!(run(&lanes(" %e = vector.extractelement %a[%n] : vector<4xf32>")).has_error);
        // fma wants floats
        assert!(
            run(
                "func.func @f(%a: vector<4xi32>) {\n %r = vector.fma %a, %a, %a : vector<4xi32>\n}"
            )
            .has_error
        );
    }

    fn memory(body: &str) -> String {
        format!(
            "func.func @f(%m: memref<?xf32>, %i: index, %n: index, %pad: f32, %a: vector<4xf32>, %b: vector<4xf32>, %q: vector<2x3xf32>, %acc: vector<4xf32>) {{\n{body}\n}}"
        )
    }

    #[test]
    fn memory_lanes_products_and_contraction_print_as_written() {
        let t = round_trip(&memory(
            " %l = vector.load %m[%i] : memref<?xf32>, vector<4xf32>\n vector.store %l, %m[%i] : memref<?xf32>, vector<4xf32>\n \
             %t = vector.transfer_read %m[%i], %pad : memref<?xf32>, vector<4xf32>\n vector.transfer_write %t, %m[%i] : vector<4xf32>, memref<?xf32>\n \
             %s = vector.shuffle %a, %b [0, 5, 1] : vector<4xf32>, vector<4xf32>\n %c = vector.shape_cast %q : vector<2x3xf32> to vector<6xf32>\n \
             %x = vector.bitcast %a : vector<4xf32> to vector<4xi32>\n %sw = vector.swizzle %x, %x : vector<4xi32>\n %r = vector.transpose %q, [1, 0] : vector<2x3xf32> to vector<3x2xf32>\n \
             %o = vector.outerproduct %a, %b : vector<4xf32>, vector<4xf32>\n %e = vector.extract %q[1, 2] : f32 from vector<2x3xf32>\n \
             %w = vector.insert %e, %q[0, 1] : f32 into vector<2x3xf32>\n %k = vector.create_mask %n : vector<4xi1>\n vector.print %w : vector<2x3xf32>\n \
             %p = vector.contract {iterator_types = [\"reduction\"]} %a, %b, %acc : vector<4xf32>, vector<4xf32> into vector<4xf32>",
        ));
        for needle in [
            "%l = vector.load %m[%i] : memref<?xf32>, vector<4xf32>",
            "vector.store %l, %m[%i] : memref<?xf32>, vector<4xf32>",
            "%t = vector.transfer_read %m[%i], %pad : memref<?xf32>, vector<4xf32>",
            "vector.transfer_write %t, %m[%i] : vector<4xf32>, memref<?xf32>",
            "%s = vector.shuffle %a, %b [0, 5, 1] : vector<4xf32>, vector<4xf32>",
            "%sw = vector.swizzle %x, %x : vector<4xi32>",
            "%c = vector.shape_cast %q : vector<2x3xf32> to vector<6xf32>",
            "%r = vector.transpose %q, [1, 0] : vector<2x3xf32> to vector<3x2xf32>",
            "%o = vector.outerproduct %a, %b : vector<4xf32>, vector<4xf32>",
            "%e = vector.extract %q[1, 2] : f32 from vector<2x3xf32>",
            "%w = vector.insert %e, %q[0, 1] : f32 into vector<2x3xf32>",
            "%k = vector.create_mask %n : vector<4xi1>",
            "vector.print %w : vector<2x3xf32>",
            "vector.contract {iterator_types = [\"reduction\"]} %a, %b, %acc : vector<4xf32>, vector<4xf32> into vector<4xf32>",
        ] {
            assert!(t.contains(needle), "{needle}: {t}");
        }
    }

    #[test]
    fn lanes_and_positions_must_fit() {
        // a lane that is not there
        assert!(
            run(&memory(
                " %s = vector.shuffle %a, %b [9] : vector<4xf32>, vector<4xf32>"
            ))
            .has_error
        );
        // vector.swizzle requires a 1D fixed integer vector (rejects floats & 2D vectors)
        assert!(
            run(&memory(
                " %s = vector.swizzle %a, %b : vector<4xf32>"
            ))
            .has_error
        );
        // as many lanes after a cast as before
        assert!(
            run(&memory(
                " %c = vector.shape_cast %q : vector<2x3xf32> to vector<5xf32>"
            ))
            .has_error
        );
        // a permutation of the dimensions
        assert!(
            run(&memory(
                " %r = vector.transpose %q, [0, 0] : vector<2x3xf32> to vector<2x3xf32>"
            ))
            .has_error
        );
        // a position inside the vector, of the type left
        assert!(
            run(&memory(
                " %e = vector.extract %q[2, 0] : f32 from vector<2x3xf32>"
            ))
            .has_error
        );
        assert!(
            run(&memory(
                " %e = vector.extract %q[1] : f32 from vector<2x3xf32>"
            ))
            .has_error
        );
        // the memory and the vector have one element type
        assert!(
            run(&memory(
                " %l = vector.load %m[%i] : memref<?xf32>, vector<4xi32>"
            ))
            .has_error
        );
        // one index per dimension
        assert!(
            run(&memory(
                " %l = vector.load %m[%i, %i] : memref<?xf32>, vector<4xf32>"
            ))
            .has_error
        );
    }
}

mod captures {
    use super::*;

    const TABLE: &str = "~write42 = [ whole = loc(\"game.dk\":42:3 to 42:25), array = loc(\"game.dk\":42:3 to 42:8), index = loc(\"game.dk\":42:9 to 42:16) ]";

    #[test]
    fn a_table_and_a_tagged_op_survive_a_round_trip() {
        let text = round_trip(&format!(
            "{TABLE}\n%a = \"d.c\"() : () -> i32 ~write42\n%b = arith.addi %a, %a : i32 ~write42 loc(\"x.dil\":1:2)"
        ));
        assert!(
            text.starts_with("~write42 = [ whole = loc(\"game.dk\":42:3 to 42:25), array = "),
            "{text}"
        );
        assert!(
            text.contains("%a = \"d.c\"() : () -> (i32) ~write42"),
            "{text}"
        );
        assert!(
            text.contains("arith.addi %a, %a : i32 ~write42 loc(\"x.dil\":1:2)"),
            "{text}"
        );
    }

    #[test]
    fn a_table_may_come_after_the_op_that_uses_it() {
        let text = round_trip(&format!("%a = \"d.c\"() : () -> i32 ~write42\n{TABLE}"));
        assert!(text.contains("~write42 = ["), "{text}");
    }

    #[test]
    fn a_tagged_location_finds_its_parts() {
        let c = run(&format!("{TABLE}\n%a = \"d.c\"() : () -> i32 ~write42"));
        assert!(!c.has_error, "{}", c.diagnostics);
        let op = c
            .module
            .block_ops(c.module.module_block())
            .next()
            .expect("an op");
        let loc = c.module.op(op).loc;
        let index = c.module.capture_span(loc, "index").expect("the index part");
        assert!(matches!(
            c.module.location(index),
            crate::parser::ir::loc::Loc::FileRange {
                line: 42,
                col: 9,
                end_line: 42,
                end_col: 16,
                ..
            }
        ));
        assert!(c.module.capture_span(loc, "nothing").is_none());
    }

    #[test]
    fn an_unknown_table_a_repeated_table_and_a_repeated_part_are_reported() {
        let c = run("%a = \"d.c\"() : () -> i32 ~nowhere");
        assert!(
            has_code(&c, "E082") && c.diagnostics.contains("capture table"),
            "{}",
            c.diagnostics
        );
        let c = run("~t = [ a = loc(\"f\":1:1) ]\n~t = [ b = loc(\"f\":2:2) ]");
        assert!(has_code(&c, "E080"), "{}", c.diagnostics);
        let c =
            run("~t = [ a = loc(\"f\":1:1), a = loc(\"f\":2:2) ]\n%a = \"d.c\"() : () -> i32 ~t");
        assert!(has_code(&c, "E193"), "{}", c.diagnostics);
    }
}

mod panics {
    use super::*;

    #[test]
    fn a_panic_and_an_assert_keep_their_message_values_and_labels() {
        let text = round_trip(
            "~w = [ whole = loc(\"g.dk\":1:1 to 1:20), index = loc(\"g.dk\":1:9 to 1:14) ]\n\
             func.func @f(%ok: i1, %i: index, %n: index) {\n\
               cf.assert %ok, f\"index {%i} is out of bounds for size {%n:u} ({index:src})\" label index f\"this index is {%i:x}\" ~w\n\
               cf.panic \"unreachable\"\n\
             }",
        );
        assert!(text.contains("cf.assert %ok, f\"index {%i} is out of bounds for size {%n:u} ({index:src})\" label index f\"this index is {%i:x}\" ~w"), "{text}");
        assert!(text.contains("cf.panic \"unreachable\""), "{text}");
    }

    #[test]
    fn the_values_of_a_message_are_operands_of_the_op() {
        let c = run(
            "func.func @f(%ok: i1, %p: !llvm.ptr, %n: index, %i: index) {\n cf.assert %ok, f\"{(%p, %n):str} at {%i}\" label x f\"{%i}\"\n}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        assert!(
            c.text
                .contains("cf.assert %ok, f\"{(%p, %n):str} at {%i}\" label x f\"{%i}\""),
            "{}",
            c.text
        );
    }

    #[test]
    fn braces_and_quotes_in_the_text_survive() {
        let text =
            round_trip("func.func @f(%i: index) {\n cf.panic f\"{{%i}} is \\\"{%i}\\\"\"\n}");
        assert!(text.contains("f\"{{%i}} is \\\"{%i}\\\"\""), "{text}");
    }

    #[test]
    fn a_brace_with_no_close_before_a_placeholder_survives() {
        let text = round_trip("func.func @f(%i: index) {\n cf.panic f\"a {{ {%i}\"\n}");
        assert!(text.contains("f\"a {{ {%i}\""), "{text}");
    }

    #[test]
    fn a_plain_assert_is_what_it_was() {
        let text = round_trip("func.func @f(%ok: i1) {\n cf.assert %ok, \"what was wrong\"\n}");
        assert!(text.contains("cf.assert %ok, \"what was wrong\""), "{text}");
    }

    #[test]
    fn a_bad_placeholder_is_reported() {
        for (text, wanted) in [
            ("f\"{(%a, %b)}\"", "pair of values is a string"),
            ("f\"{%a:q}\"", "not a spec of a value"),
            ("f\"{name}\"", "part of the source"),
        ] {
            let c = run(&format!(
                "func.func @f(%a: index, %b: index) {{\n cf.panic {text}\n}}"
            ));
            assert!(
                has_code(&c, "E194") && c.diagnostics.contains(wanted),
                "{text}: {}",
                c.diagnostics
            );
        }
    }
}
