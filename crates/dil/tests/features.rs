/// Comprehensive feature/syntax coverage tests.
/// Each test exercises a distinct language feature.
/// Run: `cargo test --test features`
/// Update snapshots: `UPDATE_EXPECT=1 cargo test --test features`
use dark_lang_dil::testing::{compile, compile_dump, compile_errors, round_trip};
use expect_test::expect;

// ── helpers ───────────────────────────────────────────────────────────────────

fn ok(src: &str) {
    compile(src).unwrap_or_else(|e| panic!("expected ok, got errors:\n{e}"));
}

fn err(src: &str) {
    assert!(
        compile(src).is_err(),
        "expected compile error but succeeded"
    );
}

// ══════════════════════════════════════════════════════════════════════════════
// 1. LITERALS
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn lit_integers() {
    let ir = compile_dump(
        r#"
        %a = arith.const 0 : !i32;
        %b = arith.const 255 : !i8;
        %c = arith.const 65536 : !i64;
        "#,
    );
    assert!(ir.contains("0 : !i32"));
    assert!(ir.contains("255 : !i8"));
    assert!(ir.contains("65536 : !i64"));
    // TODO: negative literal as module-level constant not yet supported
}

#[test]
fn lit_floats() {
    // NOTE: `0.0` panics in lexer (known bug — mantissa=0 with exponent causes
    //       out-of-bounds). Use non-zero mantissa values for now.
    let ir = compile_dump(
        r#"
        %b = arith.const 3.14 : !f64;
        %c = arith.const 2.718 : !f64;
        "#,
    );
    assert!(ir.contains("3.14"), "got: {ir}");
    assert!(ir.contains("2.718"), "got: {ir}");
}

#[test]
fn lit_bools() {
    let ir = compile_dump(
        r#"
        %t = arith.const true;
        %f = arith.const false;
        "#,
    );
    assert!(ir.contains("true"));
    assert!(ir.contains("false"));
}

#[test]
fn lit_string_alias() {
    let ir = compile_dump(r#"#msg = "hello, world";"#);
    assert!(ir.contains(r#""hello, world""#));
}

// ══════════════════════════════════════════════════════════════════════════════
// 2. TYPES
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn type_integers_all_widths() {
    ok(r#"
        func.def @f(%a: !i8, %b: !i16, %c: !i32, %d: !i64) {
            ^entry: ctrl.ret;
        }
    "#);
}

#[test]
fn type_floats_all_kinds() {
    ok(r#"
        func.def @f(%a: !f16, %b: !f32, %c: !f64) {
            ^entry: ctrl.ret;
        }
    "#);
}

#[test]
fn type_bool_index_unit_never() {
    ok(r#"
        func.def @f(%a: !bool, %b: !index) {
            ^entry: ctrl.ret;
        }
    "#);
}

#[test]
fn type_ptr() {
    ok(r#"
        func.def @f(%p: !ptr<!i32>) {
            ^entry: ctrl.ret;
        }
    "#);
}

#[test]
fn type_array_fixed() {
    ok(r#"
        func.def @f(%a: !array<!i32, 128>) {
            ^entry: ctrl.ret;
        }
    "#);
}

#[test]
fn type_vec() {
    ok(r#"
        func.def @f(%v: !vec<!f32, 4>) {
            ^entry: ctrl.ret;
        }
    "#);
}

#[test]
fn type_memref_dynamic_dims() {
    ok(r#"
        func.def @f(%A: !mem.ref<!f32, ?, ?>) {
            ^entry: ctrl.ret;
        }
    "#);
}

#[test]
fn type_memref_fixed_dims() {
    ok(r#"
        func.def @f(%A: !mem.ref<!i32, 4, 8>) {
            ^entry: ctrl.ret;
        }
    "#);
}

#[test]
fn type_memref_named_attrs() {
    let ir = compile_dump(
        r#"
        #layout = #affine.map(d0, d1; s0, s1) -> d0 * s0 + d1 * s1;
        func.def @f(%A: !mem.ref<!i32, ?, ?, layout = #layout, space = 1>) {
            ^entry: ctrl.ret;
        }
    "#,
    );
    assert!(ir.contains("layout = #layout"));
    assert!(ir.contains("space = 1"));
}

#[test]
fn type_alias() {
    let ir = compile_dump(
        r#"
        !MyInt = !i32;
        func.def @f(%x: !MyInt) {
            ^entry: ctrl.ret;
        }
    "#,
    );
    assert!(ir.contains("MyInt") || ir.contains("i32"), "got: {ir}");
}

#[test]
fn type_tuple() {
    ok(r#"
        func.def @f(%t: !tuple<!i32, !f64>) {
            ^entry: ctrl.ret;
        }
    "#);
}

// ══════════════════════════════════════════════════════════════════════════════
// 3. ATTR ALIASES
// Design: aliases (#name = ...) support affine maps and strings only.
// Integers, reals, and bools are NOT alias-able — use arith.const for those.
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn attr_alias_affine_map_no_syms() {
    round_trip(r#"#m = #affine.map(d0, d1) -> d0 + d1;"#);
}

#[test]
fn attr_alias_affine_map_syms_only() {
    round_trip(r#"#m = #affine.map(; s0) -> s0 + 1;"#);
}

#[test]
fn attr_alias_affine_map_multi_result() {
    round_trip(r#"#m = #affine.map(d0, d1) -> (d0, d1);"#);
}

#[test]
fn attr_alias_string() {
    let ir = compile_dump(r#"#msg = "hello";"#);
    assert!(ir.contains(r#""hello""#));
}

#[test]
fn attr_alias_multiple() {
    // Only affine maps and strings — no integer/real/bool aliases
    let r = compile(
        r#"
        #a = #affine.map(d0) -> d0;
        #b = #affine.map(d0) -> d0 + 1;
        #c = "label";
    "#,
    )
    .unwrap();
    assert_eq!(r.module.aliases.len(), 3);
}

#[test]
fn const_integers_via_arith() {
    // Integers/reals live as arith.const, not attr aliases
    let ir = compile_dump(
        r#"
        %zero = arith.const 0 : !i32;
        %size = arith.const 1024 : !i64;
        %pi   = arith.const 3.14 : !f64;
    "#,
    );
    assert!(ir.contains("0 : !i32"));
    assert!(ir.contains("1024 : !i64"));
    assert!(ir.contains("3.14 : !f64"));
}

// ══════════════════════════════════════════════════════════════════════════════
// 4. FUNCTIONS
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn func_no_params_no_return() {
    ok(r#"
        func.def @noop() {
            ^entry: ctrl.ret;
        }
    "#);
}

#[test]
fn func_single_param() {
    ok(r#"
        func.def @id(%x: !i32) -> !i32 {
            ^entry: ctrl.ret %x : !i32;
        }
    "#);
}

#[test]
fn func_multiple_params() {
    ok(r#"
        func.def @add3(%a: !i32, %b: !i32, %c: !i32) -> !i32 {
            ^entry:
                %ab = arith.addi %a, %b : !i32;
                %r  = arith.addi %ab, %c : !i32;
                ctrl.ret %r : !i32;
        }
    "#);
}

#[test]
fn func_float_params() {
    ok(r#"
        func.def @fadd(%a: !f64, %b: !f64) -> !f64 {
            ^entry:
                %r = arith.addf %a, %b : !f64;
                ctrl.ret %r : !f64;
        }
    "#);
}

#[test]
fn func_ssa_names_unique_per_function() {
    // %r in both functions must resolve independently
    let ir = compile_dump(
        r#"
        func.def @f1(%a: !i32) -> !i32 {
            ^entry:
                %r = arith.addi %a, %a : !i32;
                ctrl.ret %r : !i32;
        }
        func.def @f2(%a: !i32) -> !i32 {
            ^entry:
                %r = arith.muli %a, %a : !i32;
                ctrl.ret %r : !i32;
        }
    "#,
    );
    // both should show %r without cross-contamination
    assert!(ir.contains("arith.addi %a, %a"));
    assert!(ir.contains("arith.muli %a, %a"));
}

// ══════════════════════════════════════════════════════════════════════════════
// 5. ARITH OPS
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn arith_integer_binops() {
    ok(r#"
        func.def @f(%a: !i32, %b: !i32) -> !i32 {
            ^entry:
                %add  = arith.addi  %a, %b : !i32;
                %sub  = arith.subi  %a, %b : !i32;
                %mul  = arith.muli  %a, %b : !i32;
                %divs = arith.divsi %a, %b : !i32;
                %divu = arith.divui %a, %b : !i32;
                %rems = arith.remsi %a, %b : !i32;
                ctrl.ret %add : !i32;
        }
    "#);
}

#[test]
fn arith_bitwise_ops() {
    ok(r#"
        func.def @f(%a: !i32, %b: !i32) -> !i32 {
            ^entry:
                %and = arith.andi %a, %b : !i32;
                %or  = arith.ori  %a, %b : !i32;
                %xor = arith.xori %a, %b : !i32;
                %shl = arith.shli %a, %b : !i32;
                %shr = arith.shrsi %a, %b : !i32;
                ctrl.ret %and : !i32;
        }
    "#);
}

#[test]
fn arith_float_binops() {
    ok(r#"
        func.def @f(%a: !f64, %b: !f64) -> !f64 {
            ^entry:
                %add = arith.addf %a, %b : !f64;
                %sub = arith.subf %a, %b : !f64;
                %mul = arith.mulf %a, %b : !f64;
                %div = arith.divf %a, %b : !f64;
                ctrl.ret %add : !f64;
        }
    "#);
}

#[test]
fn arith_negf() {
    ok(r#"
        func.def @f(%a: !f64) -> !f64 {
            ^entry:
                %r = arith.negf %a : !f64;
                ctrl.ret %r : !f64;
        }
    "#);
}

#[test]
fn arith_select() {
    ok(r#"
        func.def @f(%c: !bool, %a: !i32, %b: !i32) -> !i32 {
            ^entry:
                %r = arith.select %c, %a, %b : !i32;
                ctrl.ret %r : !i32;
        }
    "#);
}

// == arith comparison ops

#[test]
fn arith_cmpi_all_predicates() {
    // All 10 integer comparison predicates must parse and round-trip.
    for pred in ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"] {
        let src = format!(r#"
            func.def @f(%a: !i32, %b: !i32) -> !i1 {{
                ^entry:
                    %r = arith.cmpi {pred}, %a, %b : !i32;
                    ctrl.ret %r : !i1;
            }}
        "#);
        let ir = compile_dump(&src);
        assert!(
            ir.contains(&format!("arith.cmpi {pred}")),
            "predicate `{pred}` not in output:\n{ir}"
        );
    }
}

#[test]
fn arith_cmpf_predicates() {
    for pred in ["oeq", "olt", "une", "ord"] {
        let src = format!(r#"
            func.def @f(%a: !f64, %b: !f64) -> !i1 {{
                ^entry:
                    %r = arith.cmpf {pred}, %a, %b : !f64;
                    ctrl.ret %r : !i1;
            }}
        "#);
        let ir = compile_dump(&src);
        assert!(
            ir.contains(&format!("arith.cmpf {pred}")),
            "predicate `{pred}` not in output:\n{ir}"
        );
    }
}

#[test]
fn arith_cmpi_round_trip() {
    round_trip(r#"
        func.def @cmp(%a: !i32, %b: !i32) -> !i1 {
            ^entry:
                %r = arith.cmpi slt, %a, %b : !i32;
                ctrl.ret %r : !i1;
        }
    "#);
}

// == arith cast ops

#[test]
fn arith_extsi() {
    let ir = compile_dump(r#"
        func.def @f(%a: !i8) -> !i32 {
            ^entry:
                %r = arith.extsi %a : !i8 to !i32;
                ctrl.ret %r : !i32;
        }
    "#);
    assert!(ir.contains("arith.extsi"), "got:\n{ir}");
    assert!(ir.contains("!i8"), "missing src type:\n{ir}");
    assert!(ir.contains("to"), "missing 'to':\n{ir}");
    assert!(ir.contains("!i32"), "missing dst type:\n{ir}");
}

#[test]
fn arith_extui() {
    ok(r#"
        func.def @f(%a: !i16) -> !i64 {
            ^entry:
                %r = arith.extui %a : !i16 to !i64;
                ctrl.ret %r : !i64;
        }
    "#);
}

#[test]
fn arith_trunci() {
    ok(r#"
        func.def @f(%a: !i64) -> !i32 {
            ^entry:
                %r = arith.trunci %a : !i64 to !i32;
                ctrl.ret %r : !i32;
        }
    "#);
}

#[test]
fn arith_sitofp() {
    let ir = compile_dump(r#"
        func.def @f(%a: !i32) -> !f64 {
            ^entry:
                %r = arith.sitofp %a : !i32 to !f64;
                ctrl.ret %r : !f64;
        }
    "#);
    assert!(ir.contains("arith.sitofp"), "got:\n{ir}");
    assert!(ir.contains("to"), "missing 'to':\n{ir}");
}

#[test]
fn arith_fptosi() {
    ok(r#"
        func.def @f(%a: !f32) -> !i32 {
            ^entry:
                %r = arith.fptosi %a : !f32 to !i32;
                ctrl.ret %r : !i32;
        }
    "#);
}

#[test]
fn arith_cast_round_trip() {
    round_trip(r#"
        func.def @cast(%a: !i8) -> !i64 {
            ^entry:
                %r = arith.extsi %a : !i8 to !i64;
                ctrl.ret %r : !i64;
        }
    "#);
}

#[test]
fn arith_neg_const() {
    // Negative literals use arith.const, NOT aliases.
    let ir = compile_dump(r#"
        func.def @f() -> !i32 {
            ^entry:
                %neg = arith.const -1 : !i32;
                ctrl.ret %neg : !i32;
        }
    "#);
    assert!(ir.contains("-1"), "got:\n{ir}");
}

// ══════════════════════════════════════════════════════════════════════════════
// 6. CONTROL FLOW
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn ctrl_ret_void() {
    ok(r#"
        func.def @f() {
            ^entry: ctrl.ret;
        }
    "#);
}

#[test]
fn ctrl_ret_value() {
    ok(r#"
        func.def @f(%x: !i32) -> !i32 {
            ^entry: ctrl.ret %x : !i32;
        }
    "#);
}

#[test]
fn ctrl_br_unconditional() {
    ok(r#"
        func.def @f() {
            ^entry:
                ctrl.br ^done;
            ^done:
                ctrl.ret;
        }
    "#);
}

#[test]
fn ctrl_cond_br() {
    ok(r#"
        func.def @f(%c: !bool) {
            ^entry:
                ctrl.cond_br %c, ^yes, ^no;
            ^yes:
                ctrl.ret;
            ^no:
                ctrl.ret;
        }
    "#);
}

#[test]
fn ctrl_multiple_blocks() {
    let ir = compile_dump(
        r#"
        func.def @f(%c: !bool, %a: !i32, %b: !i32) -> !i32 {
            ^entry:
                ctrl.cond_br %c, ^left, ^right;
            ^left:
                ctrl.ret %a : !i32;
            ^right:
                ctrl.ret %b : !i32;
        }
    "#,
    );
    assert!(ir.contains("^entry"));
    assert!(ir.contains("^left"));
    assert!(ir.contains("^right"));
}

// ══════════════════════════════════════════════════════════════════════════════
// 7. AFFINE OPS
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn affine_apply_bare_result() {
    ok(r#"
        func.def @f(%n: !i32, %s: !i32) -> !i32 {
            ^entry:
                %r = affine.apply #affine.map(d0; s0) -> d0 * s0 (%n, %s) : !i32;
                ctrl.ret %r : !i32;
        }
    "#);
}

#[test]
fn affine_apply_paren_result() {
    ok(r#"
        func.def @f(%n: !i32, %s: !i32) -> !i32 {
            ^entry:
                %r = affine.apply #affine.map(d0; s0) -> (d0 * s0)(%n, %s) : !i32;
                ctrl.ret %r : !i32;
        }
    "#);
}

#[test]
fn affine_apply_alias() {
    ok(r#"
        #stride_map = #affine.map(d0; s0) -> d0 * s0;
        func.def @f(%n: !i32, %s: !i32) -> !i32 {
            ^entry:
                %r = affine.apply @stride_map(%n, %s) : !i32;
                ctrl.ret %r : !i32;
        }
    "#);
}

#[test]
fn affine_map_complex_expr() {
    round_trip(
        r#"
        #m = #affine.map(d0, d1; s0, s1) -> d0 * s0 + d1 * s1;
    "#,
    );
}

#[test]
fn affine_map_ceildiv() {
    ok(r#"#m = #affine.map(d0) -> d0 ceildiv 8;"#);
}

#[test]
fn affine_map_floordiv() {
    ok(r#"#m = #affine.map(d0) -> d0 floordiv 4;"#);
}

#[test]
fn affine_map_mod() {
    ok(r#"#m = #affine.map(d0) -> d0 mod 16;"#);
}

// ══════════════════════════════════════════════════════════════════════════════
// 8. FUNC CALL
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn func_call() {
    ok(r#"
        func.def @add(%a: !i32, %b: !i32) -> !i32 {
            ^entry:
                %r = arith.addi %a, %b : !i32;
                ctrl.ret %r : !i32;
        }
        func.def @main(%x: !i32, %y: !i32) -> !i32 {
            ^entry:
                %r = func.call @add(%x, %y) : !i32;
                ctrl.ret %r : !i32;
        }
    "#);
}

// ══════════════════════════════════════════════════════════════════════════════
// 9. MODULE-LEVEL OPS
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn module_level_constants() {
    let r = compile(
        r#"
        %c0 = arith.const 0 : !i32;
        %c1 = arith.const 1 : !i32;
        %c2 = arith.const 2 : !i32;
    "#,
    )
    .unwrap();
    let body = r
        .module
        .functions
        .iter()
        .find(|f| r.module.get_ident(f.name) == "<module_body>")
        .expect("module_body");
    let ops: usize = body.blocks.iter().map(|b| b.ops.len()).sum();
    assert_eq!(ops, 3);
}

// ══════════════════════════════════════════════════════════════════════════════
// 10. ROUND-TRIP (syntax coverage)
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn roundtrip_arith_int_binops() {
    round_trip(
        r#"
        func.def @f(%a: !i32, %b: !i32) -> !i32 {
            ^entry:
                %r = arith.addi %a, %b : !i32;
                ctrl.ret %r : !i32;
        }
    "#,
    );
}

#[test]
fn roundtrip_arith_float_binops() {
    round_trip(
        r#"
        func.def @f(%a: !f64, %b: !f64) -> !f64 {
            ^entry:
                %r = arith.mulf %a, %b : !f64;
                ctrl.ret %r : !f64;
        }
    "#,
    );
}

#[test]
fn roundtrip_multi_block() {
    round_trip(
        r#"
        func.def @f(%c: !bool, %a: !i32, %b: !i32) -> !i32 {
            ^entry:
                ctrl.cond_br %c, ^left, ^right;
            ^left:
                ctrl.ret %a : !i32;
            ^right:
                ctrl.ret %b : !i32;
        }
    "#,
    );
}

#[test]
fn roundtrip_affine_aliases_all_forms() {
    round_trip(
        r#"
        #d0    = #affine.map(d0) -> d0;
        #d0d1  = #affine.map(d0, d1) -> d0 + d1;
        #sym   = #affine.map(; s0) -> s0;
        #mixed = #affine.map(d0; s0) -> d0 * s0;
        #multi = #affine.map(d0, d1) -> (d0, d1);
    "#,
    );
}

#[test]
fn roundtrip_memref_variants() {
    round_trip(
        r#"
        func.def @f(
            %a: !mem.ref<!i32, ?>,
            %b: !mem.ref<!f64, ?, ?>,
            %c: !mem.ref<!i8, 4, 8>
        ) {
            ^entry: ctrl.ret;
        }
    "#,
    );
}

#[test]
fn roundtrip_type_hierarchy() {
    round_trip(
        r#"
        func.def @types(
            %i8 : !i8,
            %i16: !i16,
            %i32: !i32,
            %i64: !i64,
            %f32: !f32,
            %f64: !f64,
            %b  : !bool,
            %idx: !index
        ) {
            ^entry: ctrl.ret;
        }
    "#,
    );
}

// ══════════════════════════════════════════════════════════════════════════════
// 11. SNAPSHOT — key output forms
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn snap_ctrl_cond_br() {
    let ir = compile_dump(
        r#"
        func.def @f(%c: !bool, %a: !i32, %b: !i32) -> !i32 {
            ^entry:
                ctrl.cond_br %c, ^left, ^right;
            ^left:
                ctrl.ret %a : !i32;
            ^right:
                ctrl.ret %b : !i32;
        }
    "#,
    );
    expect![[r#"
        func.def @f(%c : !bool, %a : !i32, %b : !i32) -> !i32 {
          ^entry:
            ctrl.cond_br %c, ^left, ^right
          ^left:
            ctrl.ret %a : !i32
          ^right:
            ctrl.ret %b : !i32
        }"#]]
    .assert_eq(ir.trim());
}

#[test]
fn snap_affine_map_forms() {
    let ir = compile_dump(
        r#"
        #id    = #affine.map(d0) -> d0;
        #scale = #affine.map(d0; s0) -> d0 * s0;
        #off   = #affine.map(d0; s0) -> d0 + s0;
        #sym   = #affine.map(; s0) -> s0 + 1;
        #empty = #affine.map() -> 0;
    "#,
    );
    expect![[r#"
        #id = #affine.map(d0) -> d0;

        #scale = #affine.map(d0; s0) -> d0 * s0;

        #off = #affine.map(d0; s0) -> d0 + s0;

        #sym = #affine.map(; s0) -> s0 + 1;

        #empty = #affine.map() -> 0;"#]]
    .assert_eq(ir.trim());
}

#[test]
fn snap_type_ptr_array_vec() {
    let ir = compile_dump(
        r#"
        func.def @f(
            %p: !ptr<!i32>,
            %a: !array<!f64, 16>,
            %v: !vec<!f32, 4>
        ) {
            ^entry: ctrl.ret;
        }
    "#,
    );
    expect![[r#"
        func.def @f(%p : !ptr<!i32>, %a : !array<!f64, 16>, %v : !vec<!f32, 4>) {
          ^entry:
            ctrl.ret
        }"#]]
    .assert_eq(ir.trim());
}
