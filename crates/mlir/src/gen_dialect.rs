//! The MLIR side of the `gen` dialect (`shim/gen/Gen.td`, `doc/generics.md` stage 3): what a generic body does to a type parameter, and the
//! parameter itself as `!gen.param<i>`, its position in the function's header.

use melior::{
    Context,
    ir::{Type, TypeLike},
};

unsafe extern "C" {
    // `shim/gen/gen.cpp`
    pub(crate) fn dark_mlir_load_gen(context: mlir_sys::MlirContext);
    fn dark_mlir_gen_param(context: mlir_sys::MlirContext, index: u32) -> mlir_sys::MlirType;
    fn dark_mlir_gen_param_index(ty: mlir_sys::MlirType) -> i32;
    // `shim/gen/specialize.cpp`
    fn dark_mlir_gen_specialize(module: mlir_sys::MlirOperation, error: *mut std::ffi::c_char, capacity: usize) -> i32;
}

/// `gen-specialize`: makes an instance of each generic function (a `func.func` with `generics`) for each set of concrete types its calls give,
/// with its `gen` ops rewritten to `arith`, points the calls at them, and removes the generic functions. The number of instances made.
pub fn specialize(module: &mut melior::ir::Module<'_>) -> Result<u32, String> {
    let mut error = vec![0 as std::ffi::c_char; 512];
    // SAFETY: the module's operation, and a buffer of the size given
    let made = unsafe { dark_mlir_gen_specialize(module.as_operation().to_raw(), error.as_mut_ptr(), error.len()) };
    if made < 0 {
        // SAFETY: the shim wrote a string ended by a zero into the buffer
        let why = unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) };
        return Err(format!("gen-specialize: {}", why.to_string_lossy()));
    }
    Ok(made as u32)
}

/// `!gen.param<index>`: the type parameter at `index` of the generic function it is used in.
pub fn param(context: &Context, index: u32) -> Type<'_> {
    // SAFETY: a type of this context, made by the dialect's own constructor (the dialect is loaded by `jit::context`)
    unsafe { Type::from_raw(dark_mlir_gen_param(context.to_raw(), index)) }
}

/// The position of a `!gen.param<i>`, or `None` for another type.
pub fn param_index(ty: Type<'_>) -> Option<u32> {
    // SAFETY: reads the type only
    let index = unsafe { dark_mlir_gen_param_index(ty.to_raw()) };
    u32::try_from(index).ok()
}

#[cfg(test)]
mod tests {
    use melior::ir::{Module, operation::OperationLike};

    use super::*;
    use crate::jit;

    const GENERIC: &str = "func.func @poly(%x: !gen.param<0>, %a: !gen.param<0>) -> !gen.param<0> {
  %xx = gen.mul %x, %x : !gen.param<0>
  %ax = gen.mul %a, %xx : !gen.param<0>
  %one = gen.one : !gen.param<0>
  %r = gen.add %ax, %one : !gen.param<0>
  %lt = gen.lt %r, %x : !gen.param<0> -> i1
  %n = gen.neg %r : !gen.param<0>
  %f = gen.cast %n : !gen.param<0> to f64
  return %r : !gen.param<0>
}
func.func @lanes(%v: vector<4x!gen.param<1>>, %m: memref<?x!gen.param<0>>) -> vector<4x!gen.param<1>> {
  %s = gen.add %v, %v : vector<4x!gen.param<1>>
  return %s : vector<4x!gen.param<1>>
}";

    #[test]
    fn generic_mlir_parses_verifies_and_prints_back() {
        let context = jit::context();
        let module = Module::parse(&context, GENERIC).expect("parses");
        assert!(module.as_operation().verify(), "verifies");
        let printed = module.as_operation().to_string();
        for op in ["gen.mul", "gen.one", "gen.lt", "gen.neg", "gen.cast", "vector<4x!gen.param<1>>", "memref<?x!gen.param<0>>"] {
            assert!(printed.contains(op), "{op}:\n{printed}");
        }
        // what it printed parses to itself
        let again = Module::parse(&context, &printed).expect("reparses");
        assert_eq!(again.as_operation().to_string(), printed);
    }

    #[test]
    fn a_param_type_is_made_and_read_back() {
        let context = jit::context();
        let t = param(&context, 3);
        assert_eq!(param_index(t), Some(3));
        assert_eq!(t.to_string(), "!gen.param<3>");
        assert_eq!(param_index(Type::index(&context)), None);
    }

    /// A generic DIL function becomes MLIR as it is: its parameters are `!gen.param<i>` and its `gen` ops cross by name.
    #[test]
    fn a_generic_dil_function_is_built_as_generic_mlir() {
        use std::sync::Arc;
        let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
        let module = dark_lang_dil::vm::parse_module(
            &ctx,
            "func.func @poly(%x: !gen.t<0: number>, %a: !gen.t<0: number>) -> !gen.t<0: number> {\n %xx = gen.mul %x, %x : !gen.t<0: number>\n %ax = gen.mul %a, %xx : !gen.t<0: number>\n \
             %one = gen.one : !gen.t<0: number>\n %r = gen.add %ax, %one : !gen.t<0: number>\n %lt = gen.lt %r, %x : !gen.t<0: number>\n %f = gen.cast %r : !gen.t<0: number> to f64\n func.return %r : !gen.t<0: number>\n}",
            "poly.dil",
        )
        .expect("parses");
        let compiled = crate::frontend::Compiled { ctx, module };
        let context = jit::context();
        let built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        assert!(built.as_operation().verify(), "verifies:\n{}", built.as_operation());
        let printed = built.as_operation().to_string();
        for want in ["!gen.param<0>", "gen.mul", "gen.one", "gen.add", "gen.lt", "gen.cast"] {
            assert!(printed.contains(want), "{want}:\n{printed}");
        }
    }

    const PROGRAM: &str = "func.func @poly(%x: !gen.t<0: number>, %a: !gen.t<0: number>, %b: !gen.t<0: number>) -> !gen.t<0: number> {\n %xx = gen.mul %x, %x : !gen.t<0: number>\n %ax = gen.mul %a, %xx : !gen.t<0: number>\n \
                           %r = gen.add %ax, %b : !gen.t<0: number>\n func.return %r : !gen.t<0: number>\n}\n\
                           func.func @shift(%a: !gen.t<0: number>) -> f64 {\n %n = gen.neg %a : !gen.t<0: number>\n %one = gen.one : !gen.t<0: number>\n %s = gen.add %n, %one : !gen.t<0: number>\n \
                           %lt = gen.lt %s, %a : !gen.t<0: number>\n %f = gen.cast %s : !gen.t<0: number> to f64\n func.return %f : f64\n}\n\
                           func.func @pi(%x: i64) -> i64 {\n %r = func.call @poly(%x, %x, %x) : (i64, i64, i64) -> i64\n func.return %r : i64\n}\n\
                           func.func @pf(%x: f64) -> f64 {\n %r = func.call @poly(%x, %x, %x) : (f64, f64, f64) -> f64\n func.return %r : f64\n}\n\
                           func.func @si(%x: i32) -> f64 {\n %r = func.call @shift(%x) : (i32) -> f64\n func.return %r : f64\n}\n\
                           func.func @sf(%x: f32) -> f64 {\n %r = func.call @shift(%x) : (f32) -> f64\n func.return %r : f64\n}";

    /// The same generic program, specialized in MLIR and run natively, and specialized in DIL and run on the VM: the same answers.
    #[test]
    fn generic_code_specialized_in_mlir_runs_natively_as_the_vm_runs_it() {
        use std::sync::Arc;

        use dark_lang_dil::vm::{Value, Vm};

        use crate::orc::OrcJit;

        let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
        let module = dark_lang_dil::vm::parse_module(&ctx, PROGRAM, "generic.dil").expect("parses");
        let compiled = crate::frontend::Compiled { ctx, module };
        let context = jit::context();
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut built).unwrap_or_else(|e| panic!("{e}"));
        let orc = OrcJit::new().expect("a JIT");
        orc.add_module(&built, 2).expect("compiles");
        // SAFETY: the functions of this module, with these signatures
        let (pi, pf, si, sf): (extern "C" fn(i64) -> i64, extern "C" fn(f64) -> f64, extern "C" fn(i32) -> f64, extern "C" fn(f32) -> f64) = unsafe {
            (
                std::mem::transmute(orc.lookup("pi").expect("pi")),
                std::mem::transmute(orc.lookup("pf").expect("pf")),
                std::mem::transmute(orc.lookup("si").expect("si")),
                std::mem::transmute(orc.lookup("sf").expect("sf")),
            )
        };

        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(PROGRAM).unwrap_or_else(|e| panic!("{e}"));
        for x in [-3i64, 0, 2, 7] {
            assert_eq!(vm.call("pi", &[Value::Int(x)]), Ok(Value::Int(pi(x))), "pi({x})");
            assert_eq!(vm.call("si", &[Value::Int(x)]), Ok(Value::Float(si(x as i32))), "si({x})");
        }
        for x in [-1.5f64, 0.0, 2.25] {
            assert_eq!(vm.call("pf", &[Value::Float(x)]), Ok(Value::Float(pf(x))), "pf({x})");
            assert_eq!(vm.call("sf", &[Value::Float(x)]), Ok(Value::Float(sf(x as f32))), "sf({x})");
        }
        assert_eq!(pi(3), 30);
        assert_eq!(sf(2.5), -1.5);
    }

    /// One instance per set of types, named after them; the generic functions are gone.
    #[test]
    fn mlir_specialization_makes_one_instance_per_set_of_types() {
        use std::sync::Arc;
        let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
        let module = dark_lang_dil::vm::parse_module(&ctx, PROGRAM, "generic.dil").expect("parses");
        let compiled = crate::frontend::Compiled { ctx, module };
        let context = jit::context();
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(specialize(&mut built), Ok(4));
        assert!(built.as_operation().verify(), "verifies:\n{}", built.as_operation());
        let printed = built.as_operation().to_string();
        for name in ["@poly$i64", "@poly$f64", "@shift$i32", "@shift$f32"] {
            assert!(printed.contains(name), "{name}:\n{printed}");
        }
        assert!(!printed.contains("gen."), "no gen op or type is left:\n{printed}");
    }

    /// A generic function nothing calls is dropped by lowering, so the rest still reaches LLVM.
    #[test]
    fn an_uncalled_generic_function_is_dropped_when_lowering() {
        use std::sync::Arc;
        let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
        let module = dark_lang_dil::vm::parse_module(
            &ctx,
            "func.func @twice(%a: !gen.t<0: number>) -> !gen.t<0: number> {\n %s = gen.add %a, %a : !gen.t<0: number>\n func.return %s : !gen.t<0: number>\n}\n\
             func.func @answer() -> i64 {\n %c = arith.constant 42 : i64\n func.return %c : i64\n}",
            "lib.dil",
        )
        .expect("parses");
        let compiled = crate::frontend::Compiled { ctx, module };
        let context = jit::context();
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut built).unwrap_or_else(|e| panic!("{e}"));
        let orc = crate::orc::OrcJit::new().expect("a JIT");
        orc.add_module(&built, 2).expect("compiles");
        // SAFETY: a function of this module, with this signature
        let answer: extern "C" fn() -> i64 = unsafe { std::mem::transmute(orc.lookup("answer").expect("answer")) };
        assert_eq!(answer(), 42);
    }

    #[test]
    fn the_verifier_rejects_mismatched_operands() {
        let context = jit::context();
        let bad = "func.func @f(%a: !gen.param<0>, %b: !gen.param<1>) -> !gen.param<0> {
  %s = gen.add %a, %b : !gen.param<0>
  return %s : !gen.param<0>
}";
        let parsed = Module::parse(&context, bad);
        assert!(parsed.is_none_or(|m| !m.as_operation().verify()), "operands of two parameters are not the same type");
    }
}
