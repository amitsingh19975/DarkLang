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
            "func.func @poly<T: number>(%x: T, %a: T) -> T {\n %xx = gen.mul %x, %x : T\n %ax = gen.mul %a, %xx : T\n \
             %one = gen.one : T\n %r = gen.add %ax, %one : T\n %lt = gen.lt %r, %x : T\n %f = gen.cast %r : T to f64\n func.return %r : T\n}",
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
