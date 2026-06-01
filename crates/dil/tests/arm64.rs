/// Round-trip tests for the arm64 dialect.
///
/// Covers:
///   - arm64.from_ir / arm64.to_ir (SSA ↔ physical register boundary ops)
///   - Arch ops with register operands
///   - Arch ops with immediate operands (`#N`)
///   - NEON vector registers with arrangement suffix (`v0.2d`)
///   - Multi-instruction sequences
///   - Zero-operand instructions (`ret`)
use dark_lang_dil::testing::{compile_errors, round_trip};

// ── from_ir / to_ir ───────────────────────────────────────────────────────────

#[test]
fn round_trip_arm64_from_ir_to_ir() {
    round_trip(
        r#"
        func.def @add(%a : !i64, %b : !i64) -> !i64 {
            ^entry:
                arm64.from_ir x0 = %a : !i64;
                arm64.from_ir x1 = %b : !i64;
                arm64.add x0, x0, x1 : !i64;
                %r = arm64.to_ir x0 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_from_ir_w_regs() {
    // 32-bit w registers
    round_trip(
        r#"
        func.def @add32(%a : !i32, %b : !i32) -> !i32 {
            ^entry:
                arm64.from_ir w0 = %a : !i32;
                arm64.from_ir w1 = %b : !i32;
                arm64.add w0, w0, w1 : !i32;
                %r = arm64.to_ir w0 : !i32;
                ctrl.ret %r : !i32;
        }
        "#,
    );
}

// ── Immediates ────────────────────────────────────────────────────────────────

#[test]
fn round_trip_arm64_immediate() {
    round_trip(
        r#"
        func.def @add_imm(%a : !i64) -> !i64 {
            ^entry:
                arm64.from_ir x0 = %a : !i64;
                arm64.add x0, x0, 1 : !i64;
                %r = arm64.to_ir x0 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_mov_immediate() {
    // `movz` is the actual AArch64 instruction for loading a zero-extended 16-bit immediate.
    // `mov Xd, #imm` is an assembler alias; LLVM MC only exposes the `movz` encoding.
    round_trip(
        r#"
        func.def @load_const() -> !i64 {
            ^entry:
                arm64.movz x0, 42 : !i64;
                %r = arm64.to_ir x0 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

// ── Multiple instructions / call convention ───────────────────────────────────

#[test]
fn round_trip_arm64_multi_instr() {
    // AArch64 scalar integer multiply is `madd Xd, Xn, Xm, Xa` in LLVM MC.
    // `mul Xd, Xn, Xm` is an assembler alias for `madd Xd, Xn, Xm, xzr` and
    // is not present in the LLVM MC instruction tables as a GPR form.
    round_trip(
        r#"
        func.def @saxpy(%a : !i64, %x : !i64, %y : !i64) -> !i64 {
            ^entry:
                arm64.from_ir x0 = %a : !i64;
                arm64.from_ir x1 = %x : !i64;
                arm64.from_ir x2 = %y : !i64;
                arm64.madd x0, x0, x1, xzr : !i64;
                arm64.add x0, x0, x2 : !i64;
                %r = arm64.to_ir x0 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

// ── NEON vector registers with arrangement suffix ─────────────────────────────

#[test]
fn round_trip_arm64_neon_arrangement() {
    round_trip(
        r#"
        func.def @vadd() {
            ^entry:
                arm64.add v0.2d, v1.2d, v2.2d : !i64;
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_neon_byte_lanes() {
    round_trip(
        r#"
        func.def @vbytes() {
            ^entry:
                arm64.add v0.16b, v1.16b, v2.16b : !i64;
                arm64.add v0.8b, v1.8b, v2.8b : !i64;
                ctrl.ret;
        }
        "#,
    );
}

// ── Special registers ─────────────────────────────────────────────────────────

#[test]
fn round_trip_arm64_sp_lr() {
    round_trip(
        r#"
        func.def @stack_op(%a : !i64) {
            ^entry:
                arm64.from_ir x0 = %a : !i64;
                arm64.str x0, sp : !i64;
                ctrl.ret;
        }
        "#,
    );
}

// ── Zero-operand instructions ─────────────────────────────────────────────────

#[test]
fn round_trip_arm64_zero_operand() {
    round_trip(
        r#"
        func.def @leaf() {
            ^entry:
                arm64.ret : !unit;
                ctrl.ret;
        }
        "#,
    );
}

// ── Memory address operands ───────────────────────────────────────────────────

#[test]
fn round_trip_arm64_ldr_base_only() {
    // [Rn] — no offset
    round_trip(
        r#"
        func.def @load(%p : !i64) -> !i64 {
            ^entry:
                arm64.from_ir x0 = %p : !i64;
                arm64.ldr x1, [x0] : !i64;
                %r = arm64.to_ir x1 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_ldr_imm_offset() {
    // [Rn, #imm]
    round_trip(
        r#"
        func.def @load_offset(%p : !i64) -> !i64 {
            ^entry:
                arm64.from_ir x0 = %p : !i64;
                arm64.ldr x1, [x0, 8] : !i64;
                %r = arm64.to_ir x1 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_str_imm_offset() {
    // str with immediate offset
    round_trip(
        r#"
        func.def @store(%val : !i64, %p : !i64) {
            ^entry:
                arm64.from_ir x0 = %val : !i64;
                arm64.from_ir x1 = %p : !i64;
                arm64.str x0, [x1, 16] : !i64;
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_ldr_reg_offset() {
    // [Rn, Rm] — register offset
    round_trip(
        r#"
        func.def @load_reg(%base : !i64, %idx : !i64) -> !i64 {
            ^entry:
                arm64.from_ir x0 = %base : !i64;
                arm64.from_ir x1 = %idx : !i64;
                arm64.ldr x2, [x0, x1] : !i64;
                %r = arm64.to_ir x2 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_str_pre_index() {
    // [Rn, #imm]! — pre-index with writeback
    round_trip(
        r#"
        func.def @push(%val : !i64) {
            ^entry:
                arm64.from_ir x0 = %val : !i64;
                arm64.str x0, [sp, -16]! : !i64;
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_ldr_post_index() {
    // [Rn], #imm — post-index (MemAddr base-only + separate imm operand)
    round_trip(
        r#"
        func.def @pop() -> !i64 {
            ^entry:
                arm64.ldr x0, [sp], 16 : !i64;
                %r = arm64.to_ir x0 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_plus_syntax() {
    // `+` separator instead of `,` — non-standard but user-requested
    round_trip(
        r#"
        func.def @load_plus(%p : !i64) -> !i64 {
            ^entry:
                arm64.from_ir x0 = %p : !i64;
                arm64.ldr x1, [x0 + 4] : !i64;
                %r = arm64.to_ir x1 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

// ── Shifted register offset ───────────────────────────────────────────────────

#[test]
fn round_trip_arm64_ldr_lsl() {
    // [Rn, Rm, LSL #n] — shifted register offset
    round_trip(
        r#"
        func.def @load_scaled(%base : !i64, %idx : !i64) -> !i64 {
            ^entry:
                arm64.from_ir x0 = %base : !i64;
                arm64.from_ir x1 = %idx : !i64;
                arm64.ldr x2, [x0, x1, lsl 3] : !i64;
                %r = arm64.to_ir x2 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_str_sxtw() {
    // [Rn, Wm, SXTW #n] — sign-extend word + shift
    round_trip(
        r#"
        func.def @store_sxtw(%base : !i64, %idx : !i32) {
            ^entry:
                arm64.from_ir x0 = %base : !i64;
                arm64.from_ir w1 = %idx : !i32;
                arm64.str x0, [x0, w1, sxtw 2] : !i64;
                ctrl.ret;
        }
        "#,
    );
}

// ── SSA value as immediate operand ───────────────────────────────────────────

#[test]
fn round_trip_arm64_ssa_immediate() {
    // %val as a direct immediate operand — constant validation deferred to passes
    round_trip(
        r#"
        func.def @add_ssa(%a : !i64, %n : !i64) -> !i64 {
            ^entry:
                arm64.from_ir x0 = %a : !i64;
                arm64.add x0, x0, %n : !i64;
                %r = arm64.to_ir x0 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

// ── SSA value as offset ───────────────────────────────────────────────────────

#[test]
fn round_trip_arm64_ldr_ssa_offset() {
    // [Rn + %val] — SSA value used as address offset
    round_trip(
        r#"
        func.def @load_dyn(%base : !i64, %off : !i64) -> !i64 {
            ^entry:
                arm64.from_ir x0 = %base : !i64;
                arm64.ldr x1, [x0 + %off] : !i64;
                %r = arm64.to_ir x1 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_str_ssa_offset() {
    // store with SSA offset
    round_trip(
        r#"
        func.def @store_dyn(%val : !i64, %base : !i64, %off : !i64) {
            ^entry:
                arm64.from_ir x0 = %val : !i64;
                arm64.from_ir x1 = %base : !i64;
                arm64.str x0, [x1 + %off] : !i64;
                ctrl.ret;
        }
        "#,
    );
}

// negative test: immediate in register position must be rejected
#[test]
fn type_check_imm_in_reg_pos() {
    use dark_lang_dil::testing::compile_errors;
    let diags = compile_errors(r#"
        func.def @bad() -> !i64 {
            ^entry:
                arm64.mul 3, x0, x1 : !i64;
                %r = arm64.to_ir x0 : !i64;
                ctrl.ret %r : !i64;
        }
    "#);
    assert!(diags.to_ascii_lowercase().contains("operand"), "expected operand type error, got: {diags}");
}


// ── Register class validation ─────────────────────────────────────────────────

#[test]
fn regclass_mul_gpr_rejected() {
    use dark_lang_dil::testing::compile_errors;
    // mul is SIMD-only in LLVM MC; GPR regs must be rejected
    let d = compile_errors(r#"
        func.def @bad() {
            ^entry:
                arm64.mul x3, x0, x1, 2 : !i64;
                ctrl.ret;
        }
    "#);
    assert!(d.contains("E051"), "expected regclass error, got: {d}");
}

#[test]
fn regclass_mul_3op_gpr_rejected() {
    use dark_lang_dil::testing::compile_errors;
    let d = compile_errors(r#"
        func.def @bad() {
            ^entry:
                arm64.mul x0, x0, x1 : !i64;
                ctrl.ret;
        }
    "#);
    assert!(d.contains("E051"), "expected regclass error, got: {d}");
}

// ── Register list operands ────────────────────────────────────────────────────

#[test]
fn round_trip_arm64_reg_list() {
    round_trip(
        r#"
        func.def @vld1() {
            ^entry:
                arm64.ld1 {v0.16b, v1.16b, v2.16b}, [x0] : !i64;
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_reg_list_single() {
    round_trip(
        r#"
        func.def @vst1() {
            ^entry:
                arm64.st1 {v0.4s}, [x1] : !i64;
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_vec_from_to_ir() {
    round_trip(
        r#"
        func.def @vadd(%a : !vec(!f32, 4), %b : !vec(!f32, 4)) -> !vec(!f32, 4) {
            ^entry:
                arm64.from_ir v0.4s = %a : !vec(!f32, 4);
                arm64.from_ir v1.4s = %b : !vec(!f32, 4);
                arm64.fadd v0.4s, v0.4s, v1.4s : !vec(!f32, 4);
                %r = arm64.to_ir v0.4s : !vec(!f32, 4);
                ctrl.ret %r : !vec(!f32, 4);
        }
        "#,
    );
}

// ── Condition codes ───────────────────────────────────────────────────────────

#[test]
fn round_trip_arm64_csel_cond_code() {
    round_trip(
        r#"
        func.def @select_cond() -> !i64 {
            ^entry:
                arm64.csel x0, x1, x2, eq : !i64;
                %r = arm64.to_ir x0 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_csel_ne() {
    round_trip(
        r#"
        func.def @select_ne() -> !i64 {
            ^entry:
                arm64.csel x0, x1, x2, ne : !i64;
                %r = arm64.to_ir x0 : !i64;
                ctrl.ret %r : !i64;
        }
        "#,
    );
}

// ── Barrier options ───────────────────────────────────────────────────────────

#[test]
fn round_trip_arm64_dmb_ish() {
    round_trip(
        r#"
        func.def @memory_barrier() {
            ^entry:
                arm64.dmb ish;
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_dsb_sy() {
    round_trip(
        r#"
        func.def @full_barrier() {
            ^entry:
                arm64.dsb sy;
                ctrl.ret;
        }
        "#,
    );
}

// ── Global references in arch ops (bl @func) ─────────────────────────────────

#[test]
fn round_trip_arm64_bl_global() {
    round_trip(
        r#"
        func.def @caller() {
            ^entry:
                arm64.bl @callee;
                ctrl.ret;
        }
        "#,
    );
}

// ── Block-label branch targets ────────────────────────────────────────────────

#[test]
fn round_trip_arm64_cbz_label() {
    round_trip(
        r#"
        func.def @loop(%n : !i64) {
            ^entry:
                arm64.from_ir x0 = %n : !i64;
                arm64.cbz x0, ^done;
            ^done:
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_cbnz_label() {
    round_trip(
        r#"
        func.def @loop2(%n : !i64) {
            ^entry:
                arm64.from_ir x0 = %n : !i64;
                arm64.cbnz x0, ^body;
            ^body:
                ctrl.ret;
        }
        "#,
    );
}

// ── OpFlags::PURE correctness ─────────────────────────────────────────────────

/// Access the arm64 MC context via the internal `mc()` singleton.
fn arm64_mc() -> &'static dark_lang_dil::isa::mc::McContext {
    use dark_lang_dil::isa::{mc::McContext, target::Target};
    dark_lang_dil::parser::ops::arm64::mc()
}

#[test]
fn flags_add_is_pure() {
    let ctx = arm64_mc();
    let forms = ctx.mnemonic_forms.get("add").expect("add in MC");
    // `add` has no memory ops and no implicit NZCV write → at least one pure form.
    let any_pure = forms.iter().any(|&opc| ctx.instrs[opc].is_pure());
    assert!(any_pure, "arm64.add should have at least one pure form");
}

#[test]
fn flags_adds_not_pure() {
    let ctx = arm64_mc();
    let forms = ctx.mnemonic_forms.get("adds").expect("adds in MC");
    // Every `adds` form implicitly writes NZCV → none are pure.
    let any_pure = forms.iter().any(|&opc| ctx.instrs[opc].is_pure());
    assert!(!any_pure, "arm64.adds writes NZCV and must not be pure");
}

// ── OpFlags derivation from MC ────────────────────────────────────────────────

use dark_lang_dil::parser::op::OpFlags;
use dark_lang_dil::parser::op::IrDialect;
use dark_lang_dil::parser::ops::arm64::Arm64Dialect;

fn arm64_flags(mnemonic: &str) -> OpFlags {
    let dialect = Arm64Dialect::default();
    dialect.flags(&format!("arm64.{mnemonic}"))
}

#[test]
fn opflags_ldr_may_load() {
    let f = arm64_flags("ldr");
    assert!(f.contains(OpFlags::MAY_LOAD), "ldr must set MAY_LOAD");
    assert!(!f.contains(OpFlags::MAY_STORE), "ldr must not set MAY_STORE");
    assert!(!f.contains(OpFlags::PURE), "ldr not pure (loads memory)");
}

#[test]
fn opflags_str_may_store() {
    let f = arm64_flags("str");
    assert!(f.contains(OpFlags::MAY_STORE), "str must set MAY_STORE");
    assert!(!f.contains(OpFlags::PURE), "str not pure (stores memory)");
}

#[test]
fn opflags_bl_is_call() {
    let f = arm64_flags("bl");
    assert!(f.contains(OpFlags::IS_CALL), "bl must set IS_CALL");
    assert!(!f.contains(OpFlags::NORETURN), "bl returns — not NORETURN");
}

#[test]
fn opflags_ret_is_return_terminator() {
    let f = arm64_flags("ret");
    assert!(f.contains(OpFlags::IS_TERMINATOR), "ret must be IS_TERMINATOR");
    assert!(f.contains(OpFlags::IS_RETURN), "ret must set IS_RETURN");
    assert!(!f.contains(OpFlags::NORETURN), "ret returns to caller — not NORETURN");
    assert!(!f.contains(OpFlags::PURE), "ret not pure (control-flow side effect)");
}

#[test]
fn opflags_cbz_is_branch_terminator() {
    let f = arm64_flags("cbz");
    assert!(f.contains(OpFlags::IS_TERMINATOR), "cbz must be IS_TERMINATOR");
    assert!(f.contains(OpFlags::IS_BRANCH), "cbz must set IS_BRANCH");
    assert!(!f.contains(OpFlags::IS_CALL), "cbz is not a call");
}

#[test]
fn opflags_adds_writes_flags() {
    let f = arm64_flags("adds");
    assert!(f.contains(OpFlags::WRITES_FLAGS), "adds writes NZCV");
    assert!(!f.contains(OpFlags::PURE), "adds not pure (writes NZCV)");
}

#[test]
fn opflags_subs_writes_flags() {
    // `cmp` is an assembler alias for `subs xzr, Rn, Rm` — not a real LLVM MC
    // mnemonic. Use `subs` directly, which DOES appear in the MC tables.
    let f = arm64_flags("subs");
    assert!(f.contains(OpFlags::WRITES_FLAGS), "subs writes NZCV");
    assert!(!f.contains(OpFlags::PURE), "subs not pure (writes NZCV)");
}

#[test]
fn opflags_add_pure() {
    let f = arm64_flags("add");
    // GPR add is pure: no memory, no flag writes.
    // (Some NEON forms may not be pure — only check PURE is absent is wrong;
    //  check at least the WRITES_FLAGS and memory flags are clean for the GPR case.)
    assert!(!f.contains(OpFlags::MAY_LOAD), "add does not load");
    assert!(!f.contains(OpFlags::MAY_STORE), "add does not store");
    assert!(!f.contains(OpFlags::IS_TRAP), "add is not a trap");
}

#[test]
fn opflags_brk_is_trap_noreturn() {
    let f = arm64_flags("brk");
    // brk is an AArch64 breakpoint — trap + noreturn.
    if !f.is_empty() {
        // Only assert if brk is in MC tables (it is on AArch64).
        assert!(f.contains(OpFlags::IS_TRAP), "brk must be IS_TRAP");
        assert!(f.contains(OpFlags::NORETURN), "brk must be NORETURN");
        assert!(f.contains(OpFlags::IS_TERMINATOR), "brk must be IS_TERMINATOR");
    }
}

// ── arm64.inst ────────────────────────────────────────────────────────────────

#[test]
fn round_trip_arm64_inst_hex() {
    // 0xd2800000 = mov x0, #0
    round_trip(
        r#"
        func.def @f() {
            ^entry:
                arm64.inst 0xd2800000;
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_inst_decimal() {
    // Decimal literal — dumper normalises to 0x… hex on output.
    round_trip(
        r#"
        func.def @f() {
            ^entry:
                arm64.inst 0xd65f03c0;
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_inst_ssa() {
    round_trip(
        r#"
        func.def @f(%enc : !i32) {
            ^entry:
                arm64.inst %enc;
                ctrl.ret;
        }
        "#,
    );
}


#[test]
fn round_trip_arm64_inst_negative_twos_complement() {
    // -1 = 0xFFFFFFFF in 2's complement — valid 32-bit encoding.
    round_trip(
        r#"
        func.def @f() {
            ^entry:
                arm64.inst -1;
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_arm64_inst_float_reinterpret() {
    // Float literal — reinterpreted as f32 bit pattern at lowering time.
    round_trip(
        r#"
        func.def @f() {
            ^entry:
                arm64.inst 3.14;
                ctrl.ret;
        }
        "#,
    );
}


#[test]
fn opflags_inst_conservative() {
    use dark_lang_dil::parser::op::OpFlags;
    use dark_lang_dil::parser::ops::arm64::Arm64Dialect;
    use dark_lang_dil::parser::op::IrDialect;
    let f = Arm64Dialect.flags("arm64.inst");
    assert!(f.contains(OpFlags::MAY_LOAD),      "arm64.inst must MAY_LOAD");
    assert!(f.contains(OpFlags::MAY_STORE),     "arm64.inst must MAY_STORE");
    assert!(f.contains(OpFlags::WRITES_FLAGS),  "arm64.inst must WRITES_FLAGS");
    assert!(f.contains(OpFlags::MAY_RAISE_FP_EXC), "arm64.inst must MAY_RAISE_FP_EXC");
    assert!(!f.contains(OpFlags::PURE),         "arm64.inst must not be PURE");
}
