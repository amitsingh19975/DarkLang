use crate::testing::convert::{round_trip, run};

/// Converts `src` and runs the dialects' own checks; the diagnostics.
fn verified(src: &str) -> String {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::parser::{pass::PassManager, verify::DialectVerifyPass};
    let mut c = run(src);
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.add(DialectVerifyPass::new());
    let _ = manager.run(&c.ctx, &mut c.module, &consumer, &codes);
    capture.take()
}

#[test]
fn generic_ops_of_the_table_dialects_round_trip() {
    for src in [
        "func.func @f(%a: vector<8xf32>) -> vector<8xf32> {\n %r = \"x86.avx.rsqrt\"(%a) : (vector<8xf32>) -> vector<8xf32>\n func.return %r : vector<8xf32>\n}",
        "%t = \"x86.amx.tile_zero\"() : () -> !x86.amx.tile<16x64xi8>",
        "\"nvvm.breakpoint\"() : () -> ()",
        "\"omp.terminator\"() : () -> ()",
    ] {
        let text = round_trip(src);
        assert!(text.contains('"'), "{text}");
    }
}

#[test]
fn a_shape_run_in_a_dialect_type_comes_back_the_same() {
    let text = round_trip("%t = \"x86.amx.tile_zero\"() : () -> !x86.amx.tile<16x64xi8>");
    assert!(text.contains("!x86.amx.tile<16x64xi8>"), "{text}");
}

#[test]
fn a_misspelled_op_and_too_many_operands_are_reported() {
    let c = verified("\"nvvm.barrier_zero\"() : () -> ()");
    assert!(c.contains("not an op of the `nvvm` dialect"), "{c}");
    let c = verified("func.func @f(%a: i32, %b: i32) {\n \"nvvm.breakpoint\"(%a, %b) : (i32, i32) -> ()\n func.return\n}");
    assert!(c.contains("takes at most 0 operand"), "{c}");
}
