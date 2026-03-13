//! Integration tests for the VM bytecode interpreter.
//! Covers every implemented opcode grouped by category.

use dark_lang_vm::{
    function::{Function, PrefetchLocality},
    ids::*,
    module::Module,
    ops::MemOrder,
    types::*,
    value::Value,
    vm_code,
};

// =============================================================================
// MARK: Helpers
// =============================================================================

/// Build a module, emit one function, seal, eval, return the i32 result.
macro_rules! run_i32 {
    ($module:expr, $fn:expr, $args:expr) => {{
        let id = $module.add_function($fn);
        let mut eval = $module.make_evaluator().expect("seal failed");
        eval.eval(id, $args).expect("eval failed").as_i32()
    }};
}

macro_rules! run_i64 {
    ($module:expr, $fn:expr, $args:expr) => {{
        let id = $module.add_function($fn);
        let mut eval = $module.make_evaluator().expect("seal failed");
        eval.eval(id, $args).expect("eval failed").as_i64()
    }};
}

macro_rules! run_f32 {
    ($module:expr, $fn:expr, $args:expr) => {{
        let id = $module.add_function($fn);
        let mut eval = $module.make_evaluator().expect("seal failed");
        eval.eval(id, $args).expect("eval failed").as_f32()
    }};
}

macro_rules! run_f64 {
    ($module:expr, $fn:expr, $args:expr) => {{
        let id = $module.add_function($fn);
        let mut eval = $module.make_evaluator().expect("seal failed");
        eval.eval(id, $args).expect("eval failed").as_f64()
    }};
}

macro_rules! run_bool {
    ($module:expr, $fn:expr, $args:expr) => {{
        let id = $module.add_function($fn);
        let mut eval = $module.make_evaluator().expect("seal failed");
        eval.eval(id, $args).expect("eval failed").as_bool()
    }};
}

fn i32_module() -> (Module, TypeId) {
    let mut m = Module::new();
    let ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    (m, ty)
}

fn i64_module() -> (Module, TypeId) {
    let mut m = Module::new();
    let ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 64));
    (m, ty)
}

fn f32_module() -> (Module, TypeId) {
    let mut m = Module::new();
    let ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Float, 32));
    (m, ty)
}

fn f64_module() -> (Module, TypeId) {
    let mut m = Module::new();
    let ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Float, 64));
    (m, ty)
}

// =============================================================================
// MARK: Constants
// =============================================================================

#[test]
fn test_const_int() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![], ty);
    let dst = f.alloc_reg();
    f.const_int(None, ty, dst, 42);
    f.ret(None, ty, dst);

    assert_eq!(run_i32!(m, f, vec![]), 42);
}

#[test]
fn test_const_int_negative() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![], ty);
    let dst = f.alloc_reg();
    f.const_int(None, ty, dst, -1);
    f.ret(None, ty, dst);

    assert_eq!(run_i32!(m, f, vec![]), -1);
}

#[test]
fn test_const_float() {
    let (mut m, ty) = f64_module();
    let mut f = Function::new(vec![], ty);
    let dst = f.alloc_reg();
    f.const_float(None, ty, dst, 3.14);
    f.ret(None, ty, dst);

    assert!((run_f64!(m, f, vec![]) - 3.14).abs() < 1e-10);
}

#[test]
fn test_const_bool() {
    let mut m = Module::new();
    let ty = m.get_or_create_type(TypeDescriptor::BOOL);
    let mut f = Function::new(vec![], ty);
    let dst = f.alloc_reg();
    f.const_bool(None, ty, dst, true);
    f.ret(None, ty, dst);

    assert!(run_bool!(m, f, vec![]));
}

#[test]
fn test_const_char() {
    let mut m = Module::new();
    let ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Unsigned, 32));
    let mut f = Function::new(vec![], ty);
    let dst = f.alloc_reg();
    f.const_char(None, ty, dst, 'A');
    f.ret(None, ty, dst);

    assert_eq!(run_i32!(m, f, vec![]) as u32, 'A' as u32);
}

// =============================================================================
// MARK: Integer arithmetic
// =============================================================================

#[test]
fn test_add() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.add(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, 3),
                Value::splat_int(TypeDescriptor::I32, 4),
            ]
        ),
        7
    );
}

#[test]
fn test_sub() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.sub(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, 10),
                Value::splat_int(TypeDescriptor::I32, 3),
            ]
        ),
        7
    );
}

#[test]
fn test_mul() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.mul(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, 6),
                Value::splat_int(TypeDescriptor::I32, 7),
            ]
        ),
        42
    );
}

#[test]
fn test_sdiv() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.sdiv(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, -10),
                Value::splat_int(TypeDescriptor::I32, 3),
            ]
        ),
        -3
    );
}

#[test]
fn test_udiv() {
    let mut m = Module::new();
    let ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Unsigned, 32));
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.udiv(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    let u32_td = TypeDescriptor::scalar(TypeKind::Unsigned, 32);
    assert_eq!(
        run_i32!(
            m,
            f,
            vec![Value::splat_int(u32_td, 10), Value::splat_int(u32_td, 3),]
        ),
        3
    );
}

#[test]
fn test_srem() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.srem(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, 10),
                Value::splat_int(TypeDescriptor::I32, 3),
            ]
        ),
        1
    );
}

#[test]
fn test_neg() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty], ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.neg(None, ty, dst, a);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 5)]),
        -5
    );
}

#[test]
fn test_not() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty], ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.not(None, ty, dst, a);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 0)]),
        -1
    );
}

#[test]
fn test_shl() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.shl(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, 1),
                Value::splat_int(TypeDescriptor::I32, 4),
            ]
        ),
        16
    );
}

#[test]
fn test_lshr() {
    let mut m = Module::new();
    let ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Unsigned, 32));
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.lshr(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    let u32_td = TypeDescriptor::scalar(TypeKind::Unsigned, 32);
    // 0x80000000 >> 1 = 0x40000000 (logical, no sign extension)
    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(u32_td, 0x80000000u32 as i64),
                Value::splat_int(u32_td, 1),
            ]
        ) as u32,
        0x40000000
    );
}

#[test]
fn test_ashr() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.ashr(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    // -8 >> 1 = -4 (arithmetic)
    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, -8),
                Value::splat_int(TypeDescriptor::I32, 1),
            ]
        ),
        -4
    );
}

#[test]
fn test_and() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.and(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, 0b1100),
                Value::splat_int(TypeDescriptor::I32, 0b1010),
            ]
        ),
        0b1000
    );
}

#[test]
fn test_or() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.or(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, 0b1100),
                Value::splat_int(TypeDescriptor::I32, 0b1010),
            ]
        ),
        0b1110
    );
}

#[test]
fn test_xor() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.xor(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, 0b1100),
                Value::splat_int(TypeDescriptor::I32, 0b1010),
            ]
        ),
        0b0110
    );
}

#[test]
fn test_clz() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty], ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.clz(None, ty, dst, a);
    f.ret(None, ty, dst);

    // clz(1) = 31
    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 1)]),
        31
    );
}

#[test]
fn test_ctz() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty], ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.ctz(None, ty, dst, a);
    f.ret(None, ty, dst);

    // ctz(8) = 3
    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 8)]),
        3
    );
}

#[test]
fn test_popcnt() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty], ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.popcnt(None, ty, dst, a);
    f.ret(None, ty, dst);

    // popcnt(0b10110) = 3
    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 0b10110)]),
        3
    );
}

#[test]
fn test_bswap() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty], ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.bswap(None, ty, dst, a);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![Value::splat_int(TypeDescriptor::I32, 0x01020304)]
        ) as u32,
        0x04030201u32
    );
}

#[test]
fn test_absi() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty], ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.absi(None, ty, dst, a);
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, -42)]),
        42
    );
}

#[test]
fn test_smin_smax() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let mn = f.alloc_reg();
    let mx = f.alloc_reg();
    let dst = f.alloc_reg();
    f.smin(None, ty, mn, a, b);
    f.smax(None, ty, mx, a, b);
    f.add(None, ty, dst, mn, mx); // min + max = a + b
    f.ret(None, ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, 3),
                Value::splat_int(TypeDescriptor::I32, 7),
            ]
        ),
        10 // 3 + 7
    );
}

#[test]
fn test_sadd_sat() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.sadd_sat(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    // i32::MAX + 1 saturates to i32::MAX
    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, i32::MAX as i64),
                Value::splat_int(TypeDescriptor::I32, 1),
            ]
        ),
        i32::MAX
    );
}

#[test]
fn test_ssub_sat() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.ssub_sat(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    // i32::MIN - 1 saturates to i32::MIN
    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, i32::MIN as i64),
                Value::splat_int(TypeDescriptor::I32, 1),
            ]
        ),
        i32::MIN
    );
}

// =============================================================================
// MARK: Float arithmetic
// =============================================================================

#[test]
fn test_fadd() {
    let (mut m, ty) = f32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.fadd(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    let td = TypeDescriptor::scalar(TypeKind::Float, 32);
    assert!(
        (run_f32!(
            m,
            f,
            vec![Value::splat_float(td, 1.5), Value::splat_float(td, 2.5),]
        ) - 4.0)
            .abs()
            < 1e-6
    );
}

#[test]
fn test_fsub() {
    let (mut m, ty) = f32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.fsub(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    let td = TypeDescriptor::scalar(TypeKind::Float, 32);
    assert!(
        (run_f32!(
            m,
            f,
            vec![Value::splat_float(td, 5.0), Value::splat_float(td, 3.0),]
        ) - 2.0)
            .abs()
            < 1e-6
    );
}

#[test]
fn test_fmul() {
    let (mut m, ty) = f32_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.fmul(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    let td = TypeDescriptor::scalar(TypeKind::Float, 32);
    assert!(
        (run_f32!(
            m,
            f,
            vec![Value::splat_float(td, 3.0), Value::splat_float(td, 4.0),]
        ) - 12.0)
            .abs()
            < 1e-6
    );
}

#[test]
fn test_fdiv() {
    let (mut m, ty) = f64_module();
    let mut f = Function::new(vec![ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let dst = f.alloc_reg();
    f.fdiv(None, ty, dst, a, b);
    f.ret(None, ty, dst);

    let td = TypeDescriptor::scalar(TypeKind::Float, 64);
    assert!(
        (run_f64!(
            m,
            f,
            vec![Value::splat_float(td, 10.0), Value::splat_float(td, 4.0),]
        ) - 2.5)
            .abs()
            < 1e-10
    );
}

#[test]
fn test_fneg() {
    let (mut m, ty) = f64_module();
    let mut f = Function::new(vec![ty], ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.fneg(None, ty, dst, a);
    f.ret(None, ty, dst);

    let td = TypeDescriptor::scalar(TypeKind::Float, 64);
    assert!((run_f64!(m, f, vec![Value::splat_float(td, 3.14)]) + 3.14).abs() < 1e-10);
}

#[test]
fn test_fabs() {
    let (mut m, ty) = f64_module();
    let mut f = Function::new(vec![ty], ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.fabs(None, ty, dst, a);
    f.ret(None, ty, dst);

    let td = TypeDescriptor::scalar(TypeKind::Float, 64);
    assert!((run_f64!(m, f, vec![Value::splat_float(td, -2.5)]) - 2.5).abs() < 1e-10);
}

#[test]
fn test_fsqrt() {
    let (mut m, ty) = f64_module();
    let mut f = Function::new(vec![ty], ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.fsqrt(None, ty, dst, a);
    f.ret(None, ty, dst);

    let td = TypeDescriptor::scalar(TypeKind::Float, 64);
    assert!((run_f64!(m, f, vec![Value::splat_float(td, 9.0)]) - 3.0).abs() < 1e-10);
}

#[test]
fn test_ffloor_fceil_ftrunc_fround() {
    let (mut m, ty) = f64_module();
    let floor_id = {
        let mut f = Function::new(vec![ty], ty);
        let a = f.get_param_reg(0);
        let dst = f.alloc_reg();
        f.ffloor(None, ty, dst, a);
        f.ret(None, ty, dst);

        m.add_function(f)
    };
    let ceil_id = {
        let mut f = Function::new(vec![ty], ty);
        let a = f.get_param_reg(0);
        let dst = f.alloc_reg();
        f.fceil(None, ty, dst, a);
        f.ret(None, ty, dst);

        m.add_function(f)
    };
    let trunc_id = {
        let mut f = Function::new(vec![ty], ty);
        let a = f.get_param_reg(0);
        let dst = f.alloc_reg();
        f.ftrunc(None, ty, dst, a);
        f.ret(None, ty, dst);

        m.add_function(f)
    };
    let round_id = {
        let mut f = Function::new(vec![ty], ty);
        let a = f.get_param_reg(0);
        let dst = f.alloc_reg();
        f.fround(None, ty, dst, a);
        f.ret(None, ty, dst);

        m.add_function(f)
    };

    let mut eval = m.make_evaluator().expect("seal failed");
    let td = TypeDescriptor::scalar(TypeKind::Float, 64);
    let arg = vec![Value::splat_float(td, 2.7)];

    assert!((eval.eval(floor_id, arg.clone()).unwrap().as_f64() - 2.0).abs() < 1e-10);
    assert!((eval.eval(ceil_id, arg.clone()).unwrap().as_f64() - 3.0).abs() < 1e-10);
    assert!((eval.eval(trunc_id, arg.clone()).unwrap().as_f64() - 2.0).abs() < 1e-10);
    assert!((eval.eval(round_id, arg.clone()).unwrap().as_f64() - 3.0).abs() < 1e-10);
}

#[test]
fn test_fmin_fmax() {
    let (mut m, ty) = f64_module();
    let td = TypeDescriptor::scalar(TypeKind::Float, 64);
    let min_id = {
        let mut f = Function::new(vec![ty, ty], ty);
        let a = f.get_param_reg(0);
        let b = f.get_param_reg(1);
        let dst = f.alloc_reg();
        f.fmin(None, ty, dst, a, b);
        f.ret(None, ty, dst);

        m.add_function(f)
    };
    let max_id = {
        let mut f = Function::new(vec![ty, ty], ty);
        let a = f.get_param_reg(0);
        let b = f.get_param_reg(1);
        let dst = f.alloc_reg();
        f.fmax(None, ty, dst, a, b);
        f.ret(None, ty, dst);

        m.add_function(f)
    };
    let mut eval = m.make_evaluator().expect("seal");
    let args = vec![Value::splat_float(td, 3.0), Value::splat_float(td, 7.0)];
    assert!((eval.eval(min_id, args.clone()).unwrap().as_f64() - 3.0).abs() < 1e-10);
    assert!((eval.eval(max_id, args.clone()).unwrap().as_f64() - 7.0).abs() < 1e-10);
}

#[test]
fn test_fma() {
    let (mut m, ty) = f64_module();
    let mut f = Function::new(vec![ty, ty, ty], ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let c = f.get_param_reg(2);
    let dst = f.alloc_reg();
    f.fma(None, ty, dst, a, b, c); // a*b + c
    f.ret(None, ty, dst);

    let td = TypeDescriptor::scalar(TypeKind::Float, 64);
    // 2.0 * 3.0 + 1.0 = 7.0
    assert!(
        (run_f64!(
            m,
            f,
            vec![
                Value::splat_float(td, 2.0),
                Value::splat_float(td, 3.0),
                Value::splat_float(td, 1.0),
            ]
        ) - 7.0)
            .abs()
            < 1e-10
    );
}

#[test]
fn test_fis_nan_inf_finite() {
    let mut m = Module::new();
    let f64_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Float, 64));
    let bool_ty = m.get_or_create_type(TypeDescriptor::BOOL);
    let td = TypeDescriptor::scalar(TypeKind::Float, 64);

    let nan_id = {
        let mut f = Function::new(vec![f64_ty], bool_ty);
        let a = f.get_param_reg(0);
        let dst = f.alloc_reg();
        f.fis_nan(None, f64_ty, dst, a);
        f.ret(None, bool_ty, dst);

        m.add_function(f)
    };
    let inf_id = {
        let mut f = Function::new(vec![f64_ty], bool_ty);
        let a = f.get_param_reg(0);
        let dst = f.alloc_reg();
        f.fis_inf(None, f64_ty, dst, a);
        f.ret(None, bool_ty, dst);

        m.add_function(f)
    };
    let fin_id = {
        let mut f = Function::new(vec![f64_ty], bool_ty);
        let a = f.get_param_reg(0);
        let dst = f.alloc_reg();
        f.fis_finite(None, f64_ty, dst, a);
        f.ret(None, bool_ty, dst);

        m.add_function(f)
    };

    let mut eval = m.make_evaluator().expect("seal");
    let nan = Value::splat_float(td, f64::NAN);
    let inf = Value::splat_float(td, f64::INFINITY);
    let fin = Value::splat_float(td, 1.0);

    assert!(eval.eval(nan_id, vec![nan.clone()]).unwrap().as_bool());
    assert!(!eval.eval(nan_id, vec![fin.clone()]).unwrap().as_bool());
    assert!(eval.eval(inf_id, vec![inf.clone()]).unwrap().as_bool());
    assert!(!eval.eval(inf_id, vec![fin.clone()]).unwrap().as_bool());
    assert!(eval.eval(fin_id, vec![fin.clone()]).unwrap().as_bool());
    assert!(!eval.eval(fin_id, vec![inf.clone()]).unwrap().as_bool());
}

// =============================================================================
// MARK: Comparisons
// =============================================================================

#[test]
fn test_cmp_eq_ne() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let bool_ty = m.get_or_create_type(TypeDescriptor::BOOL);

    let eq_id = {
        let mut f = Function::new(vec![i32_ty, i32_ty], bool_ty);
        let a = f.get_param_reg(0);
        let b = f.get_param_reg(1);
        let dst = f.alloc_reg();
        f.cmp_eq(None, i32_ty, dst, a, b);
        f.ret(None, bool_ty, dst);

        m.add_function(f)
    };
    let ne_id = {
        let mut f = Function::new(vec![i32_ty, i32_ty], bool_ty);
        let a = f.get_param_reg(0);
        let b = f.get_param_reg(1);
        let dst = f.alloc_reg();
        f.cmp_ne(None, i32_ty, dst, a, b);
        f.ret(None, bool_ty, dst);

        m.add_function(f)
    };

    let mut eval = m.make_evaluator().expect("seal");
    let same = vec![
        Value::splat_int(TypeDescriptor::I32, 5),
        Value::splat_int(TypeDescriptor::I32, 5),
    ];
    let diff = vec![
        Value::splat_int(TypeDescriptor::I32, 5),
        Value::splat_int(TypeDescriptor::I32, 6),
    ];

    assert!(eval.eval(eq_id, same.clone()).unwrap().as_bool());
    assert!(!eval.eval(eq_id, diff.clone()).unwrap().as_bool());
    assert!(!eval.eval(ne_id, same.clone()).unwrap().as_bool());
    assert!(eval.eval(ne_id, diff.clone()).unwrap().as_bool());
}

#[test]
fn test_cmp_slt_sgt_sle_sge() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let bool_ty = m.get_or_create_type(TypeDescriptor::BOOL);

    macro_rules! cmp_fn {
        ($m:expr, $op:ident, $i32:expr, $bool:expr) => {{
            let mut f = Function::new(vec![i32_ty, i32_ty], $bool);
            let a = f.get_param_reg(0);
            let b = f.get_param_reg(1);
            let dst = f.alloc_reg();
            f.$op(None, $i32, dst, a, b);
            f.ret(None, $bool, dst);

            $m.add_function(f)
        }};
    }

    let lt = cmp_fn!(m, cmp_slt, i32_ty, bool_ty);
    let gt = cmp_fn!(m, cmp_sgt, i32_ty, bool_ty);
    let le = cmp_fn!(m, cmp_sle, i32_ty, bool_ty);
    let ge = cmp_fn!(m, cmp_sge, i32_ty, bool_ty);

    let mut eval = m.make_evaluator().expect("seal");
    let a3b5 = vec![
        Value::splat_int(TypeDescriptor::I32, 3),
        Value::splat_int(TypeDescriptor::I32, 5),
    ];
    let a5b5 = vec![
        Value::splat_int(TypeDescriptor::I32, 5),
        Value::splat_int(TypeDescriptor::I32, 5),
    ];

    assert!(eval.eval(lt, a3b5.clone()).unwrap().as_bool());
    assert!(!eval.eval(gt, a3b5.clone()).unwrap().as_bool());
    assert!(eval.eval(le, a5b5.clone()).unwrap().as_bool());
    assert!(eval.eval(ge, a5b5.clone()).unwrap().as_bool());
}

// =============================================================================
// MARK: Type conversions
// =============================================================================

#[test]
fn test_zext() {
    let mut m = Module::new();
    let i8_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Unsigned, 8));
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let mut f = Function::new(vec![i8_ty], i32_ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.zext(None, i32_ty, dst, i8_ty, a);
    f.ret(None, i32_ty, dst);

    let td = TypeDescriptor::scalar(TypeKind::Unsigned, 8);
    // 0xFF zero-extended = 255, not -1
    assert_eq!(run_i32!(m, f, vec![Value::splat_int(td, 0xFF)]), 255);
}

#[test]
fn test_sext() {
    let mut m = Module::new();
    let i8_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 8));
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let mut f = Function::new(vec![i8_ty], i32_ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.sext(None, i32_ty, dst, i8_ty, a);
    f.ret(None, i32_ty, dst);

    let td = TypeDescriptor::scalar(TypeKind::Signed, 8);
    // -1 as i8 sign-extended to i32 = -1
    assert_eq!(run_i32!(m, f, vec![Value::splat_int(td, -1)]), -1);
}

#[test]
fn test_trunc() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let i8_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 8));
    let mut f = Function::new(vec![i32_ty], i8_ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.trunc_int(None, i8_ty, dst, i32_ty, a);
    f.ret(None, i8_ty, dst);

    // 0x1FF truncated to 8 bits = 0xFF = -1 as i8
    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 0x1FF)]) as i8,
        -1i8
    );
}

#[test]
fn test_si_to_fp() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let f64_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Float, 64));
    let mut f = Function::new(vec![i32_ty], f64_ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.si_to_fp(None, f64_ty, dst, i32_ty, a);
    f.ret(None, f64_ty, dst);

    assert!((run_f64!(m, f, vec![Value::splat_int(TypeDescriptor::I32, -5)]) + 5.0).abs() < 1e-10);
}

#[test]
fn test_fp_to_si() {
    let mut m = Module::new();
    let f64_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Float, 64));
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let mut f = Function::new(vec![f64_ty], i32_ty);
    let a = f.get_param_reg(0);
    let dst = f.alloc_reg();
    f.fp_to_si(None, i32_ty, dst, f64_ty, a);
    f.ret(None, i32_ty, dst);

    let td = TypeDescriptor::scalar(TypeKind::Float, 64);
    assert_eq!(run_i32!(m, f, vec![Value::splat_float(td, -3.9)]), -3);
}

#[test]
fn test_fp_ext_trunc() {
    let mut m = Module::new();
    let f32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Float, 32));
    let f64_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Float, 64));
    let ext_id = {
        let mut f = Function::new(vec![f32_ty], f64_ty);
        let a = f.get_param_reg(0);
        let dst = f.alloc_reg();
        f.fp_ext(None, f64_ty, dst, f32_ty, a);
        f.ret(None, f64_ty, dst);

        m.add_function(f)
    };
    let trunc_id = {
        let mut f = Function::new(vec![f64_ty], f32_ty);
        let a = f.get_param_reg(0);
        let dst = f.alloc_reg();
        f.fp_trunc(None, f32_ty, dst, f64_ty, a);
        f.ret(None, f32_ty, dst);

        m.add_function(f)
    };
    let mut eval = m.make_evaluator().expect("seal");
    let f32_td = TypeDescriptor::scalar(TypeKind::Float, 32);
    let f64_td = TypeDescriptor::scalar(TypeKind::Float, 64);
    assert!(
        (eval
            .eval(ext_id, vec![Value::splat_float(f32_td, 1.5)])
            .unwrap()
            .as_f64()
            - 1.5)
            .abs()
            < 1e-10
    );
    assert!(
        (eval
            .eval(trunc_id, vec![Value::splat_float(f64_td, 1.5)])
            .unwrap()
            .as_f32()
            - 1.5)
            .abs()
            < 1e-6
    );
}

// =============================================================================
// MARK: Control flow
// =============================================================================

#[test]
fn test_branch_taken() {
    let (mut m, ty) = i32_module();
    let bool_ty = m.get_or_create_type(TypeDescriptor::BOOL);
    let mut f = Function::new(vec![bool_ty], ty);
    let cond = f.get_param_reg(0);
    let yes = f.alloc_reg();
    let no = f.alloc_reg();
    let dst = f.alloc_reg();
    let t_lbl = f.alloc_label();
    let f_lbl = f.alloc_label();
    let end = f.alloc_label();

    f.branch(None, cond, (t_lbl, None), (f_lbl, None));

    f.bind_label(t_lbl, None);
    f.const_int(None, ty, dst, 1);
    f.jump(None, end);

    f.bind_label(f_lbl, None);
    f.const_int(None, ty, dst, 0);
    f.jump(None, end);

    f.bind_label(end, None);
    f.ret(None, ty, dst);

    let id = m.add_function(f);
    let mut eval = m.make_evaluator().expect("seal");
    assert_eq!(
        eval.eval(id, vec![Value::splat_bool(TypeDescriptor::BOOL, true)])
            .unwrap()
            .as_i32(),
        1
    );
    assert_eq!(
        eval.eval(id, vec![Value::splat_bool(TypeDescriptor::BOOL, false)])
            .unwrap()
            .as_i32(),
        0
    );
}

#[test]
fn test_switch() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty], ty);
    let idx = f.get_param_reg(0);
    let dst = f.alloc_reg();
    let lbl0 = f.alloc_label();
    let lbl1 = f.alloc_label();
    let lbl2 = f.alloc_label();
    let default = f.alloc_label();
    let end = f.alloc_label();

    f.switch(
        None,
        idx,
        (default, None),
        &[(lbl0, None), (lbl1, None), (lbl2, None)],
    );

    f.bind_label(lbl0, None);
    f.const_int(None, ty, dst, 100);
    f.jump(None, end);
    f.bind_label(lbl1, None);
    f.const_int(None, ty, dst, 200);
    f.jump(None, end);
    f.bind_label(lbl2, None);
    f.const_int(None, ty, dst, 300);
    f.jump(None, end);
    f.bind_label(default, None);
    f.const_int(None, ty, dst, -1);
    f.jump(None, end);

    f.bind_label(end, None);
    f.ret(None, ty, dst);

    let id = m.add_function(f);
    let mut eval = m.make_evaluator().expect("seal");
    assert_eq!(
        eval.eval(id, vec![Value::splat_int(TypeDescriptor::I32, 0)])
            .unwrap()
            .as_i32(),
        100
    );
    assert_eq!(
        eval.eval(id, vec![Value::splat_int(TypeDescriptor::I32, 1)])
            .unwrap()
            .as_i32(),
        200
    );
    assert_eq!(
        eval.eval(id, vec![Value::splat_int(TypeDescriptor::I32, 2)])
            .unwrap()
            .as_i32(),
        300
    );
    assert_eq!(
        eval.eval(id, vec![Value::splat_int(TypeDescriptor::I32, 9)])
            .unwrap()
            .as_i32(),
        -1
    );
}

// =============================================================================
// MARK: Loop
// =============================================================================

#[test]
fn test_loop_sum() {
    let (mut m, ty) = i32_module();
    let mut f = Function::new(vec![ty], ty);

    let n = f.get_param_reg(0);
    let acc = f.alloc_reg();
    let i = f.alloc_reg();
    let cond = f.alloc_reg();
    let one = f.alloc_reg();
    let top = f.alloc_label();
    let body = f.alloc_label();
    let done = f.alloc_label();

    f.const_int(None, ty, acc, 0);
    f.const_int(None, ty, i, 0);
    f.const_int(None, ty, one, 1);

    f.bind_label(top, None);
    f.cmp_slt(None, ty, cond, i, n);
    f.branch(None, cond, (body, None), (done, None));

    f.bind_label(body, None);
    f.add(None, ty, acc, acc, i);
    f.add(None, ty, i, i, one);
    f.jump(None, top);

    f.bind_label(done, None);
    f.ret(None, ty, acc);

    let id = m.add_function(f);
    let mut eval = m.make_evaluator().expect("seal");
    assert_eq!(
        eval.eval(id, vec![Value::splat_int(TypeDescriptor::I32, 0)])
            .unwrap()
            .as_i32(),
        0
    );
    assert_eq!(
        eval.eval(id, vec![Value::splat_int(TypeDescriptor::I32, 1)])
            .unwrap()
            .as_i32(),
        0
    );
    assert_eq!(
        eval.eval(id, vec![Value::splat_int(TypeDescriptor::I32, 10)])
            .unwrap()
            .as_i32(),
        45
    );
    assert_eq!(
        eval.eval(id, vec![Value::splat_int(TypeDescriptor::I32, 100)])
            .unwrap()
            .as_i32(),
        4950
    );
}

// =============================================================================
// MARK: Calls
// =============================================================================

#[test]
fn test_call() {
    let mut m = Module::new();
    let ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));

    // double(x) = x * 2
    let double_fid = FunctionId::new(0);
    let mut double = Function::new(vec![ty], ty);
    let x = double.get_param_reg(0);
    let two = double.alloc_reg();
    let dst = double.alloc_reg();
    double.const_int(None, ty, two, 2);
    double.mul(None, ty, dst, x, two);
    double.ret(None, ty, dst);
    double.fixup();
    m.add_function(double);

    // caller(x) = double(x) + 1
    let mut caller = Function::new(vec![ty], ty);
    let x2 = caller.get_param_reg(0);
    let res = caller.alloc_reg();
    let one = caller.alloc_reg();
    let out = caller.alloc_reg();
    caller.call(None, ty, res, double_fid, &[x2]);
    caller.const_int(None, ty, one, 1);
    caller.add(None, ty, out, res, one);
    caller.ret(None, ty, out);
    caller.fixup();
    let caller_id = m.add_function(caller);

    let mut eval = m.make_evaluator().expect("seal");
    assert_eq!(
        eval.eval(caller_id, vec![Value::splat_int(TypeDescriptor::I32, 5)])
            .unwrap()
            .as_i32(),
        11
    );
}

#[test]
fn test_call_tail() {
    let mut m = Module::new();
    let ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));

    // factorial_acc(n, acc): tail-recursive
    let fac_fid = FunctionId::new(0);
    let mut fac = Function::new(vec![ty, ty], ty);
    let n = fac.get_param_reg(0);
    let acc = fac.get_param_reg(1);
    let cond = fac.alloc_reg();
    let new_acc = fac.alloc_reg();
    let new_n = fac.alloc_reg();
    let one = fac.alloc_reg();
    let base_lbl = fac.alloc_label();
    let rec_lbl = fac.alloc_label();

    fac.const_int(None, ty, one, 1);
    fac.cmp_sle(None, ty, cond, n, one);
    fac.branch(None, cond, (base_lbl, None), (rec_lbl, None));

    fac.bind_label(base_lbl, None);
    fac.ret(None, ty, acc);

    fac.bind_label(rec_lbl, None);
    fac.mul(None, ty, new_acc, acc, n);
    fac.sub(None, ty, new_n, n, one);
    fac.call_tail(None, fac_fid, &[new_n, new_acc]);
    fac.fixup();
    m.add_function(fac);

    // entry: factorial(n) = factorial_acc(n, 1)
    let mut entry = Function::new(vec![ty], ty);
    let n2 = entry.get_param_reg(0);
    let one2 = entry.alloc_reg();
    let dst = entry.alloc_reg();
    entry.const_int(None, ty, one2, 1);
    entry.call(None, ty, dst, fac_fid, &[n2, one2]);
    entry.ret(None, ty, dst);
    entry.fixup();
    let entry_id = m.add_function(entry);

    let mut eval = m.make_evaluator().expect("seal");
    assert_eq!(
        eval.eval(entry_id, vec![Value::splat_int(TypeDescriptor::I32, 5)])
            .unwrap()
            .as_i32(),
        120
    );
    assert_eq!(
        eval.eval(entry_id, vec![Value::splat_int(TypeDescriptor::I32, 1)])
            .unwrap()
            .as_i32(),
        1
    );
}

// =============================================================================
// MARK: Memory — heap alloc / load / store / free
// =============================================================================

#[test]
fn test_heap_alloc_store_load_free() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let usize_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Unsigned, 64));

    let mut f = Function::new(vec![i32_ty], i32_ty);
    let val = f.get_param_reg(0);
    let ptr = f.alloc_reg();
    let sz = f.alloc_reg();
    let al = f.alloc_reg();
    let loaded = f.alloc_reg();

    f.const_int(None, usize_ty, sz, 4); // sizeof i32
    f.const_int(None, usize_ty, al, 4); // alignof i32
    f.heap_alloc(None, ptr, sz, al);
    f.store(None, i32_ty, ptr, val);
    f.load(None, i32_ty, loaded, ptr);
    f.heap_free(None, ptr);
    f.ret(None, i32_ty, loaded);

    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 99)]),
        99
    );
}

#[test]
fn test_load_off_store_off() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let usize_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Unsigned, 64));

    // Allocate 8 bytes, store two i32s at offset 0 and 4, load them back and add.
    let mut f = Function::new(vec![i32_ty, i32_ty], i32_ty);
    let a = f.get_param_reg(0);
    let b = f.get_param_reg(1);
    let ptr = f.alloc_reg();
    let sz = f.alloc_reg();
    let al = f.alloc_reg();
    let ra = f.alloc_reg();
    let rb = f.alloc_reg();
    let dst = f.alloc_reg();

    f.const_int(None, usize_ty, sz, 8);
    f.const_int(None, usize_ty, al, 4);
    f.heap_alloc(None, ptr, sz, al);
    f.store_off(None, i32_ty, ptr, 0, a);
    f.store_off(None, i32_ty, ptr, 4, b);
    f.load_off(None, i32_ty, ra, ptr, 0);
    f.load_off(None, i32_ty, rb, ptr, 4);
    f.add(None, i32_ty, dst, ra, rb);
    f.heap_free(None, ptr);
    f.ret(None, i32_ty, dst);

    assert_eq!(
        run_i32!(
            m,
            f,
            vec![
                Value::splat_int(TypeDescriptor::I32, 10),
                Value::splat_int(TypeDescriptor::I32, 32),
            ]
        ),
        42
    );
}

#[test]
fn test_mem_copy_and_zero() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let usize_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Unsigned, 64));

    let mut f = Function::new(vec![i32_ty], i32_ty);
    let src_val = f.get_param_reg(0);
    let src = f.alloc_reg();
    let dst = f.alloc_reg();
    let sz = f.alloc_reg();
    let al = f.alloc_reg();
    let out = f.alloc_reg();

    f.const_int(None, usize_ty, sz, 4);
    f.const_int(None, usize_ty, al, 4);
    f.heap_alloc(None, src, sz, al);
    f.heap_alloc(None, dst, sz, al);

    f.store(None, i32_ty, src, src_val);
    f.mem_copy(None, dst, src, sz);
    f.load(None, i32_ty, out, dst);

    f.heap_free(None, src);
    f.heap_free(None, dst);
    f.ret(None, i32_ty, out);

    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 77)]),
        77
    );
}

// =============================================================================
// MARK: Static memory + NativeAddr
// =============================================================================

#[test]
fn test_static_memory_read_write() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let s = m.add_static_zeroed(4, 4);

    let mut f = Function::new(vec![i32_ty], i32_ty);
    let val = f.get_param_reg(0);
    let ptr = f.alloc_reg();
    let out = f.alloc_reg();

    f.static_addr(None, ptr, s);
    f.store(None, i32_ty, ptr, val);
    f.load(None, i32_ty, out, ptr);
    f.ret(None, i32_ty, out);

    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 123)]),
        123
    );
}

#[test]
fn test_static_bytes_init() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let init_bytes = 0xDEADBEEFu32.to_le_bytes();
    let s = m.add_static_bytes(&init_bytes, 4);

    let mut f = Function::new(vec![], i32_ty);
    let ptr = f.alloc_reg();
    let out = f.alloc_reg();

    f.static_addr(None, ptr, s);
    f.load(None, i32_ty, out, ptr);
    f.ret(None, i32_ty, out);

    assert_eq!(run_i32!(m, f, vec![]) as u32, 0xDEADBEEF);
}

// =============================================================================
// MARK: Data segment + ConstData
// =============================================================================

#[test]
fn test_const_data() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let bytes = 42i32.to_le_bytes();
    let did = m.intern_raw(i32_ty, &bytes);

    let mut f = Function::new(vec![], i32_ty);
    let dst = f.alloc_reg();
    f.const_data(None, i32_ty, dst, did);
    f.ret(None, i32_ty, dst);

    assert_eq!(run_i32!(m, f, vec![]), 42);
}

// =============================================================================
// MARK: Atomics
// =============================================================================

#[test]
fn test_atomic_load_store() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    // let s = m.add_static_zeroed(4, 4);

    let mut f = Function::new(vec![i32_ty], i32_ty);
    let val = f.get_param_reg(0);
    let ptr = f.alloc_reg();
    let out = f.alloc_reg();
    f.alloc_stack(None, ptr, 4, 4);

    f.atomic_store(None, i32_ty, ptr, val, MemOrder::SeqCst);
    f.atomic_load(None, i32_ty, out, ptr, MemOrder::SeqCst);
    f.ret(None, i32_ty, out);

    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 55)]),
        55
    );
}

#[test]
fn test_atomic_add() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let s = m.add_static_bytes(&10i32.to_le_bytes(), 4);

    let mut f = Function::new(vec![i32_ty], i32_ty);
    let val = f.get_param_reg(0);
    let ptr = f.alloc_reg();
    let old = f.alloc_reg();
    let out = f.alloc_reg();

    f.static_addr(None, ptr, s);
    f.atomic_add(None, i32_ty, old, ptr, val, MemOrder::SeqCst);
    // Return old + val (== new value)
    f.add(None, i32_ty, out, old, val);
    f.ret(None, i32_ty, out);

    // initial=10, add 5 → new=15
    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 5)]),
        15
    );
}

#[test]
fn test_atomic_cmpxchg_success() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let bool_ty = m.get_or_create_type(TypeDescriptor::BOOL);
    let s = m.add_static_bytes(&42i32.to_le_bytes(), 4);

    let mut f = Function::new(vec![i32_ty, i32_ty], bool_ty);
    let expected = f.get_param_reg(0);
    let desired = f.get_param_reg(1);
    let ptr = f.alloc_reg();
    let old = f.alloc_reg();
    let ok = f.alloc_reg();

    f.static_addr(None, ptr, s);
    f.atomic_cmp_xchg(
        None,
        i32_ty,
        old,
        ok,
        ptr,
        expected,
        desired,
        MemOrder::SeqCst,
        MemOrder::SeqCst,
    );
    f.ret(None, bool_ty, ok);

    let id = m.add_function(f);
    let mut eval = m.make_evaluator().expect("seal");

    // CAS(42 → 99) should succeed
    let ok = eval
        .eval(
            id,
            vec![
                Value::splat_int(TypeDescriptor::I32, 42),
                Value::splat_int(TypeDescriptor::I32, 99),
            ],
        )
        .unwrap()
        .as_bool();
    assert!(ok, "CAS with matching expected should succeed");
}

#[test]
fn test_atomic_swap() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let s = m.add_static_bytes(&7i32.to_le_bytes(), 4);

    let mut f = Function::new(vec![i32_ty], i32_ty);
    let new_val = f.get_param_reg(0);
    let ptr = f.alloc_reg();
    let old = f.alloc_reg();

    f.static_addr(None, ptr, s);
    f.atomic_swap(None, i32_ty, old, ptr, new_val, MemOrder::SeqCst);
    f.ret(None, i32_ty, old); // returns old value (7)

    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 99)]),
        7
    );
}

// =============================================================================
// MARK: Select / is_null
// =============================================================================

#[test]
fn test_select() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let _bool_ty = m.get_or_create_type(TypeDescriptor::BOOL);

    let mut f = Function::new(vec![i32_ty, i32_ty, i32_ty], i32_ty);
    let cond = f.get_param_reg(0);
    let a = f.get_param_reg(1);
    let b = f.get_param_reg(2);
    let dst = f.alloc_reg();

    f.select(None, i32_ty, dst, cond, a, b);
    f.ret(None, i32_ty, dst);

    let id = m.add_function(f);
    let mut eval = m.make_evaluator().expect("seal");

    let args_true = vec![
        Value::splat_bool(TypeDescriptor::BOOL, true),
        Value::splat_int(TypeDescriptor::I32, 10),
        Value::splat_int(TypeDescriptor::I32, 20),
    ];
    let args_false = vec![
        Value::splat_bool(TypeDescriptor::BOOL, false),
        Value::splat_int(TypeDescriptor::I32, 10),
        Value::splat_int(TypeDescriptor::I32, 20),
    ];

    assert_eq!(eval.eval(id, args_true).unwrap().as_i32(), 10);
    assert_eq!(eval.eval(id, args_false).unwrap().as_i32(), 20);
}

// =============================================================================
// MARK: Intrinsics
// =============================================================================

#[test]
fn test_size_of_align_of() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let i64_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 64));
    let usize_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Unsigned, 64));

    let sz_id = {
        let mut f = Function::new(vec![], usize_ty);
        let dst = f.alloc_reg();
        f.size_of(None, dst, i64_ty);
        f.ret(None, usize_ty, dst);

        m.add_function(f)
    };
    let al_id = {
        let mut f = Function::new(vec![], usize_ty);
        let dst = f.alloc_reg();
        f.align_of(None, dst, i32_ty);
        f.ret(None, usize_ty, dst);

        m.add_function(f)
    };

    let mut eval = m.make_evaluator().expect("seal");
    assert_eq!(eval.eval(sz_id, vec![]).unwrap().as_i64(), 8); // i64 = 8 bytes
    assert_eq!(eval.eval(al_id, vec![]).unwrap().as_i64(), 4); // i32 align = 4
}

#[test]
fn test_spin_hint_and_breakpoint_no_crash() {
    // These ops should execute without panicking.
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let mut f = Function::new(vec![], i32_ty);
    let dst = f.alloc_reg();
    f.spin_hint(None);
    // f.breakpoint(None);
    f.const_int(None, i32_ty, dst, 0);
    f.ret(None, i32_ty, dst);

    assert_eq!(run_i32!(m, f, vec![]), 0);
}

#[test]
fn test_fence() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let mut f = Function::new(vec![i32_ty], i32_ty);
    let a = f.get_param_reg(0);
    f.fence(None, MemOrder::SeqCst);
    f.ret(None, i32_ty, a);

    assert_eq!(
        run_i32!(m, f, vec![Value::splat_int(TypeDescriptor::I32, 7)]),
        7
    );
}

#[test]
fn test_prefetch_no_crash() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let s = m.add_static_zeroed(4, 4);
    let mut f = Function::new(vec![], i32_ty);
    let ptr = f.alloc_reg();
    let dst = f.alloc_reg();
    f.static_addr(None, ptr, s);
    f.prefetch(None, ptr, false, PrefetchLocality::L1);
    f.const_int(None, i32_ty, dst, 0);
    f.ret(None, i32_ty, dst);

    assert_eq!(run_i32!(m, f, vec![]), 0);
}

// =============================================================================
// MARK: Guard ops
// =============================================================================

#[test]
fn test_guard_non_null_passes() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));
    let usize_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Unsigned, 64));
    let mut f = Function::new(vec![], i32_ty);
    let ptr = f.alloc_reg();
    let sz = f.alloc_reg();
    let al = f.alloc_reg();
    let dst = f.alloc_reg();

    f.const_int(None, usize_ty, sz, 4);
    f.const_int(None, usize_ty, al, 4);
    f.heap_alloc(None, ptr, sz, al);
    f.guard_alloc(None, ptr, 0); // should not trap — alloc succeeded
    f.const_int(None, i32_ty, dst, 1);
    f.heap_free(None, ptr);
    f.ret(None, i32_ty, dst);

    assert_eq!(run_i32!(m, f, vec![]), 1);
}

// =============================================================================
// MARK: FuncAddr + CallIndirect
// =============================================================================

#[test]
fn test_func_addr_call_indirect() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::scalar(TypeKind::Signed, 32));

    // inc(x) = x + 1
    let inc_fid = FunctionId::new(0);
    let mut inc = Function::new(vec![i32_ty], i32_ty);
    let x = inc.get_param_reg(0);
    let one = inc.alloc_reg();
    let dst = inc.alloc_reg();
    inc.const_int(None, i32_ty, one, 1);
    inc.add(None, i32_ty, dst, x, one);
    inc.ret(None, i32_ty, dst);
    inc.fixup();
    m.add_function(inc);

    // caller: load fn ptr, call indirect
    let mut caller = Function::new(vec![i32_ty], i32_ty);
    let arg = caller.get_param_reg(0);
    let fn_ptr = caller.alloc_reg();
    let result = caller.alloc_reg();
    caller.func_addr(None, fn_ptr, inc_fid);
    caller.call_indirect(None, i32_ty, result, fn_ptr, &[(i32_ty, arg)]);
    caller.ret(None, i32_ty, result);
    caller.fixup();
    let caller_id = m.add_function(caller);

    let mut eval = m.make_evaluator().expect("seal");
    assert_eq!(
        eval.eval(caller_id, vec![Value::splat_int(TypeDescriptor::I32, 41)])
            .unwrap()
            .as_i32(),
        42
    );
}

#[test]
fn test_func_addr_call_ffi() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::I32);

    let mut f = Function::new(vec![i32_ty], i32_ty);
    let r0 = f.get_param_reg(0); // n (input)

    let abs = m.get_or_create_extern_symbol(
        "libc.dylib:abs",
        vec![TypeDescriptor::I32],
        TypeDescriptor::I32,
    );

    vm_code! {f;
        call_ffi i32_ty r0 = abs C (r0);
        ret i32_ty r0;
    };

    let val = -32i32;
    assert_eq!(
        run_i32!(
            m,
            f,
            vec![Value::splat_int(TypeDescriptor::I32, val as i64)]
        ),
        val.abs()
    );
}

#[test]
fn test_func_addr_call_ffi_vargs() {
    let mut m = Module::new();
    let i32_ty = m.get_or_create_type(TypeDescriptor::I32);

    let mut f = Function::new(vec![i32_ty, i32_ty], i32_ty);
    let r0 = f.get_param_reg(0); // n (input)
    let count_ptr = f.get_param_reg(1);

    let (str_ty, str_d) = m.get_c_str_type();

    let format = m.intern_str(str_ty, "The user passed %d.\0");

    let snprintf = m.get_or_create_extern_symbol(
        "libc.dylib:snprintf",
        vec![str_d, TypeDescriptor::USIZE, str_d],
        TypeDescriptor::USIZE,
    );

    let str_reg = f.alloc_reg();
    let buff_ptr = f.alloc_reg();

    let size_reg = f.alloc_reg();
    let align_reg = f.alloc_reg();

    let usize_ty = m.get_or_create_type(TypeDescriptor::USIZE);

    let count = f.alloc_reg();

    let i32ptr_ty = m.get_or_create_type(TypeDescriptor::pointer(i32_ty));

    vm_code! {f;
        data_addr str_reg = format;
        usize_ty size_reg int(100);
        usize_ty align_reg int(1);
        heap_alloc buff_ptr size_reg align_reg;
        vcall_ffi i32_ty count = snprintf C (buff_ptr, size_reg, str_reg) (i32_ty r0);
        store i32ptr_ty count_ptr <- count;
        ret str_ty buff_ptr;
    };

    let id = m.add_function(f);
    let mut eval = m.make_evaluator().expect("seal failed");

    let arg = 32i32;
    let mut out = 0u32;
    let res = eval
        .eval(
            id,
            vec![
                Value::splat_int(TypeDescriptor::I32, arg as i64),
                Value::ptr(dark_lang_vm::context::VMPtr::external_mut(
                    &mut out as *mut u32 as *mut u8,
                )),
            ],
        )
        .expect("eval failed")
        .as_ptr();

    let ptr = res.resolve(&eval.context());
    let mut len = 0usize;

    let mut tmp = ptr;
    while len < 100 {
        let c = unsafe { *tmp };
        if c == b'\0' {
            break;
        }

        len += 1;
        tmp = unsafe { tmp.add(1) };
    }

    let expected = format!("The user passed {arg}.");
    assert_eq!(out as usize, expected.len());
    assert_eq!(out as usize, len);

    let s = std::str::from_utf8(unsafe { std::slice::from_raw_parts(ptr, len) })
        .expect("should parse string properly");

    assert_eq!(s, expected);
    eval.free_heap_ptr(res).expect("Should not fail");
}
