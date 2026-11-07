//! `lower-math`: a `math` function on a float becomes a call of the library function of that name.
//!
//! ```text
//! %r = math.sin %x : f32      =>   %r = func.call @sinf(%x) : (f32) -> f32
//! %r = math.sin %y : f64      =>   %r = func.call @sin(%y) : (f64) -> f64
//! ```
//!
//! The program declares what it calls (`func.func private @sinf(f32) -> f32`), as it does for `@alloc`: which math
//! library backs a program is its choice. A target with an instruction for the function does not run this pass.
//! Only scalar `f32` and `f64` are lowered, and only the functions a C library has; the others (`rsqrt`, `ipowi`,
//! the classifications, and anything on a vector or a tensor) are left as they are.

use smallvec::smallvec;

use crate::parser::{
    ir::{attr::AttrValue, ids::ValueId, loc::TokenSpanIndex, types::{FloatKind, Type}},
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet},
};

/// The `math` ops and the C function each is.
const FUNCTIONS: &[(&str, &str)] = &[
    ("math.absf", "fabs"),
    ("math.acos", "acos"),
    ("math.acosh", "acosh"),
    ("math.asin", "asin"),
    ("math.asinh", "asinh"),
    ("math.atan", "atan"),
    ("math.atan2", "atan2"),
    ("math.atanh", "atanh"),
    ("math.cbrt", "cbrt"),
    ("math.ceil", "ceil"),
    ("math.copysign", "copysign"),
    ("math.cos", "cos"),
    ("math.cosh", "cosh"),
    ("math.erf", "erf"),
    ("math.erfc", "erfc"),
    ("math.exp", "exp"),
    ("math.exp2", "exp2"),
    ("math.expm1", "expm1"),
    ("math.floor", "floor"),
    ("math.fma", "fma"),
    ("math.log", "log"),
    ("math.log10", "log10"),
    ("math.log1p", "log1p"),
    ("math.log2", "log2"),
    ("math.powf", "pow"),
    ("math.round", "round"),
    ("math.roundeven", "roundeven"),
    ("math.sin", "sin"),
    ("math.sinh", "sinh"),
    ("math.sqrt", "sqrt"),
    ("math.tan", "tan"),
    ("math.tanh", "tanh"),
    ("math.trunc", "trunc"),
];

pub fn lower_math() -> PatternPass {
    let mut set = PatternSet::new();
    for &(op, function) in FUNCTIONS {
        set.on(op).named("math-to-libm").run(move |rw, op| {
            let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
            let ty = rw.module().value(*rw.results(op).first()?).ty;
            let suffix = match rw.ctx().get_type(ty)? {
                Type::Float(FloatKind::F32) => "f",
                Type::Float(FloatKind::F64) => "",
                _ => return None,
            };
            let name = rw.module().intern_ident(&format!("{function}{suffix}"));
            let sym = rw.ctx().intern_attr(AttrValue::SymbolRef(smallvec![name], TokenSpanIndex::INVALID));
            rw.replace_with(op, OpSpec::new("func.call").operands(&operands).result(ty).attr("callee", sym))
        });
    }
    PatternPass::new("lower-math", set).with_config(GreedyConfig { reseed: false, ..GreedyConfig::default() })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    };
    use crate::testing::convert::run;

    #[test]
    fn a_math_function_on_a_float_is_a_call_of_its_library_function() {
        let mut c = run("func.func private @sinf(f32) -> f32\nfunc.func private @pow(f64, f64) -> f64\n\
            func.func @f(%x: f32, %y: f64, %v: vector<4xf32>) -> (f32, f64, vector<4xf32>) {\n %a = math.sin %x : f32\n %b = math.powf %y, %y : f64\n %c = math.exp %v : vector<4xf32>\n \
            func.return %a, %b, %c : f32, f64, vector<4xf32>\n}");
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse("lower-math", &registry).unwrap());
        manager.run(&c.ctx, &mut c.module, &consumer, &codes).expect("lowers");
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        assert!(text.contains("= func.call @sinf(%x) : (f32) -> (f32)"), "{text}");
        assert!(text.contains("= func.call @pow(%y, %y) : (f64, f64) -> (f64)"), "{text}");
        // a vector is not a scalar: left as it is
        assert!(text.contains("math.exp %v : vector<4xf32>"), "{text}");
    }
}
