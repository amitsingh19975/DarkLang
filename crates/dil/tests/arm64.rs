/// Round-trip tests for the arm64 dialect.
///
/// Covers:
///   - arm64.from_ir / arm64.to_ir (SSA ↔ physical register boundary ops)
///   - Arch ops with register operands
///   - Arch ops with immediate operands (`#N`)
///   - NEON vector registers with arrangement suffix (`v0.2d`)
///   - Multi-instruction sequences
///   - Zero-operand instructions (`ret`)
use dark_lang_dil::testing::round_trip;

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
    round_trip(
        r#"
        func.def @saxpy(%a : !i64, %x : !i64, %y : !i64) -> !i64 {
            ^entry:
                arm64.from_ir x0 = %a : !i64;
                arm64.from_ir x1 = %x : !i64;
                arm64.from_ir x2 = %y : !i64;
                arm64.mul x0, x0, x1 : !i64;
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

